import ast
import math
import operator
import os
import re
import numpy as np

try:
    import jax
    import jax.numpy as jnp
except ImportError:  # pragma: no cover - fallback when running lightweight tests without JAX
    jax = None
    jnp = np

from bayesian_queue_verifier import run_empirical_verification, sample_posterior_rho

# ==============================================================================
# HEURISTIC DISCOVERY LOOP
# Purpose: The cybernetic loop that forces an LLM to evolve capacity bounds
#          until the deterministic verifier cannot falsify them.
# ==============================================================================

_MAX_AST_NODES = 256
_MAX_AST_DEPTH = 32
_MAX_STATEMENTS = 32
_MAX_EXPONENT_ABS = 100.0


class UnsafeBoundError(ValueError):
    """Raised when candidate LLM code violates the safe mathematical AST whitelist."""


def _safe_max(*args):
    if len(args) == 1:
        return jnp.max(args[0])
    return max(args)


def _safe_min(*args):
    if len(args) == 1:
        return jnp.min(args[0])
    return min(args)


def _safe_percentile(a, q):
    return jnp.percentile(jnp.asarray(a), q)


def _safe_quantile(a, q):
    return jnp.quantile(jnp.asarray(a), q)


def _safe_mean(a):
    return jnp.mean(jnp.asarray(a))


def _safe_var(a):
    return jnp.var(jnp.asarray(a))


def _safe_std(a):
    return jnp.std(jnp.asarray(a))


def _safe_median(a):
    return jnp.median(jnp.asarray(a))


def _safe_sum(a):
    return jnp.sum(jnp.asarray(a))


def _safe_abs(a):
    return jnp.abs(a)


def _safe_sqrt(a):
    return jnp.sqrt(a)


def _safe_log(a):
    return jnp.log(a)


def _safe_log1p(a):
    return jnp.log1p(a)


def _safe_exp(a):
    return jnp.exp(a)


def _safe_clip(a, lo, hi):
    return jnp.clip(a, lo, hi)


_SAFE_ARRAY_FUNCS = {
    "percentile": _safe_percentile,
    "quantile": _safe_quantile,
    "mean": _safe_mean,
    "var": _safe_var,
    "std": _safe_std,
    "median": _safe_median,
    "max": _safe_max,
    "min": _safe_min,
    "sum": _safe_sum,
    "abs": _safe_abs,
    "sqrt": _safe_sqrt,
    "log": _safe_log,
    "log1p": _safe_log1p,
    "exp": _safe_exp,
    "clip": _safe_clip,
    "float": float,
}

_SAFE_MATH_FUNCS = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log1p": math.log1p,
    "exp": math.exp,
    "fabs": math.fabs,
    "isfinite": math.isfinite,
}

_SAFE_NAMESPACE_FUNCS = {
    "jnp": _SAFE_ARRAY_FUNCS,
    "np": _SAFE_ARRAY_FUNCS,
    "math": _SAFE_MATH_FUNCS,
}

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_SAFE_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_SAFE_CMPOPS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def _check_safe_identifier(name: str, kind: str = "identifier") -> None:
    if not name or name.startswith("_") or "__" in name:
        raise UnsafeBoundError(f"Disallowed private/dunder {kind}: {name!r}")


def _validate_ast_limits(node: ast.AST) -> None:
    total = 0

    def _walk(cur: ast.AST, depth: int) -> None:
        nonlocal total
        total += 1
        if total > _MAX_AST_NODES:
            raise UnsafeBoundError(f"AST exceeds maximum allowed node count ({_MAX_AST_NODES}).")
        if depth > _MAX_AST_DEPTH:
            raise UnsafeBoundError(f"AST exceeds maximum allowed depth ({_MAX_AST_DEPTH}).")
        for child in ast.iter_child_nodes(cur):
            _walk(child, depth + 1)

    _walk(node, 0)


def _validate_expr(node: ast.AST, defined_vars: set[str]) -> None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return
        raise UnsafeBoundError(f"Disallowed constant type: {type(node.value).__name__}")

    if isinstance(node, ast.Name):
        _check_safe_identifier(node.id, "variable")
        if node.id not in defined_vars:
            raise UnsafeBoundError(f"Reference to undefined or disallowed name: {node.id!r}")
        return

    if isinstance(node, ast.UnaryOp):
        if type(node.op) not in _SAFE_UNARYOPS:
            raise UnsafeBoundError(f"Disallowed unary operator: {type(node.op).__name__}")
        _validate_expr(node.operand, defined_vars)
        return

    if isinstance(node, ast.BinOp):
        if type(node.op) not in _SAFE_BINOPS and not isinstance(node.op, ast.Pow):
            raise UnsafeBoundError(f"Disallowed binary operator: {type(node.op).__name__}")
        _validate_expr(node.left, defined_vars)
        _validate_expr(node.right, defined_vars)
        return

    if isinstance(node, ast.BoolOp):
        if not isinstance(node.op, (ast.And, ast.Or)):
            raise UnsafeBoundError(f"Disallowed boolean operator: {type(node.op).__name__}")
        for val in node.values:
            _validate_expr(val, defined_vars)
        return

    if isinstance(node, ast.Compare):
        _validate_expr(node.left, defined_vars)
        for op, comp in zip(node.ops, node.comparators):
            if type(op) not in _SAFE_CMPOPS:
                raise UnsafeBoundError(f"Disallowed comparison operator: {type(op).__name__}")
            _validate_expr(comp, defined_vars)
        return

    if isinstance(node, ast.IfExp):
        _validate_expr(node.test, defined_vars)
        _validate_expr(node.body, defined_vars)
        _validate_expr(node.orelse, defined_vars)
        return

    if isinstance(node, (ast.Tuple, ast.List)):
        if len(node.elts) > 16:
            raise UnsafeBoundError("Tuple/List literal exceeds maximum length (16).")
        for elt in node.elts:
            _validate_expr(elt, defined_vars)
        return

    if isinstance(node, ast.Call):
        if node.keywords:
            raise UnsafeBoundError("Keyword arguments are not permitted in safe bound expressions.")
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                raise UnsafeBoundError("Starred arguments are not permitted.")
            _validate_expr(arg, defined_vars)

        if isinstance(node.func, ast.Name):
            _check_safe_identifier(node.func.id, "function")
            if node.func.id not in _SAFE_ARRAY_FUNCS:
                raise UnsafeBoundError(f"Call to disallowed function: {node.func.id!r}")
            return

        if isinstance(node.func, ast.Attribute):
            _check_safe_identifier(node.func.attr, "attribute")
            if not isinstance(node.func.value, ast.Name):
                raise UnsafeBoundError("Attribute access is only allowed on whitelisted math namespaces (jnp, np, math).")
            ns = node.func.value.id
            if ns not in _SAFE_NAMESPACE_FUNCS or node.func.attr not in _SAFE_NAMESPACE_FUNCS[ns]:
                raise UnsafeBoundError(f"Call to disallowed attribute: {ns}.{node.func.attr}")
            return

        raise UnsafeBoundError(f"Disallowed call target: {type(node.func).__name__}")

    if isinstance(node, ast.Attribute):
        raise UnsafeBoundError(f"Direct attribute access is disallowed: .{node.attr}")

    raise UnsafeBoundError(f"Disallowed AST expression node: {type(node).__name__}")


def _eval_expr(node: ast.AST, env: dict):
    if isinstance(node, ast.Constant):
        return node.value

    if isinstance(node, ast.Name):
        return env[node.id]

    if isinstance(node, ast.UnaryOp):
        return _SAFE_UNARYOPS[type(node.op)](_eval_expr(node.operand, env))

    if isinstance(node, ast.BinOp):
        left = _eval_expr(node.left, env)
        right = _eval_expr(node.right, env)
        if isinstance(node.op, ast.Pow):
            if float(jnp.max(jnp.abs(jnp.asarray(right)))) > _MAX_EXPONENT_ABS:
                raise UnsafeBoundError(f"Exponent magnitude exceeds safe limit ({_MAX_EXPONENT_ABS}).")
            return left ** right
        return _SAFE_BINOPS[type(node.op)](left, right)

    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            res = True
            for val in node.values:
                res = bool(_eval_expr(val, env))
                if not res:
                    return False
            return res
        res = False
        for val in node.values:
            res = bool(_eval_expr(val, env))
            if res:
                return True
        return res

    if isinstance(node, ast.Compare):
        left = _eval_expr(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_expr(comp, env)
            if not bool(_SAFE_CMPOPS[type(op)](left, right)):
                return False
            left = right
        return True

    if isinstance(node, ast.IfExp):
        return _eval_expr(node.body, env) if bool(_eval_expr(node.test, env)) else _eval_expr(node.orelse, env)

    if isinstance(node, ast.Tuple):
        return tuple(_eval_expr(e, env) for e in node.elts)

    if isinstance(node, ast.List):
        return [_eval_expr(e, env) for e in node.elts]

    if isinstance(node, ast.Call):
        eval_args = [_eval_expr(arg, env) for arg in node.args]
        if isinstance(node.func, ast.Name):
            fn = _SAFE_ARRAY_FUNCS[node.func.id]
        else:
            fn = _SAFE_NAMESPACE_FUNCS[node.func.value.id][node.func.attr]
        return fn(*eval_args)

    raise UnsafeBoundError(f"Unsupported AST node at runtime: {type(node).__name__}")


def compile_safe_candidate_bound(python_code: str):
    """Parse, AST-validate, and compile candidate code into a safe callable without exec()/eval().

    Accepts either:
      1. `def llm_candidate_bound(rho_samples): ... return <expr>` using only whitelisted math ops
         and simple assignments (no imports, no dunder attributes, no arbitrary builtins).
      2. A standalone whitelisted expression over `rho_samples`.
    """
    source = (python_code or "").strip()
    if not source:
        raise UnsafeBoundError("Candidate bound code is empty.")

    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise UnsafeBoundError(f"Syntax error in candidate bound: {exc}") from exc

    _validate_ast_limits(tree)

    if len(tree.body) != 1:
        raise UnsafeBoundError("Candidate code must contain a single function definition or expression (no imports or extra statements).")

    stmt = tree.body[0]

    if isinstance(stmt, ast.Expr):
        expr_node = stmt.value
        _validate_expr(expr_node, {"rho_samples"})

        def _expr_bound(rho_samples):
            return bool(_eval_expr(expr_node, {"rho_samples": jnp.asarray(rho_samples)}))

        return _expr_bound

    if not isinstance(stmt, ast.FunctionDef):
        raise UnsafeBoundError(f"Disallowed top-level statement: {type(stmt).__name__}")

    if stmt.name != "llm_candidate_bound":
        raise UnsafeBoundError(f"Function must be named 'llm_candidate_bound', got {stmt.name!r}")
    if stmt.decorator_list:
        raise UnsafeBoundError("Decorators are not permitted on candidate bound functions.")
    if (
        stmt.args.posonlyargs
        or stmt.args.kwonlyargs
        or stmt.args.vararg
        or stmt.args.kwarg
        or stmt.args.defaults
        or len(stmt.args.args) != 1
    ):
        raise UnsafeBoundError("llm_candidate_bound must take exactly one positional argument (rho_samples).")

    param_name = stmt.args.args[0].arg
    _check_safe_identifier(param_name, "parameter")

    body = list(stmt.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]

    if not body or len(body) > _MAX_STATEMENTS:
        raise UnsafeBoundError(f"Function body must have between 1 and {_MAX_STATEMENTS} statements.")

    defined_vars = {param_name}
    assignments: list[tuple[str, ast.AST]] = []
    return_expr: ast.AST | None = None

    for idx, node in enumerate(body):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise UnsafeBoundError("Import statements are forbidden inside candidate bounds.")
        if isinstance(node, ast.Assign):
            if idx == len(body) - 1:
                raise UnsafeBoundError("Function must end with a return statement.")
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                raise UnsafeBoundError("Only simple single-variable assignments are allowed.")
            target_name = node.targets[0].id
            _check_safe_identifier(target_name, "variable")
            if target_name in _SAFE_NAMESPACE_FUNCS or target_name in _SAFE_ARRAY_FUNCS:
                raise UnsafeBoundError(f"Cannot shadow whitelisted math symbol: {target_name!r}")
            _validate_expr(node.value, defined_vars)
            defined_vars.add(target_name)
            assignments.append((target_name, node.value))
        elif isinstance(node, ast.Return):
            if idx != len(body) - 1 or node.value is None:
                raise UnsafeBoundError("Function must have a single final return <expr> statement.")
            _validate_expr(node.value, defined_vars)
            return_expr = node.value
        else:
            raise UnsafeBoundError(f"Disallowed statement inside llm_candidate_bound: {type(node).__name__}")

    if return_expr is None:
        raise UnsafeBoundError("Function must end with a return statement.")

    def _fn_bound(rho_samples):
        env = {param_name: jnp.asarray(rho_samples)}
        for target_name, expr_node in assignments:
            env[target_name] = _eval_expr(expr_node, env)
        return bool(_eval_expr(return_expr, env))

    return _fn_bound


def query_llm_agent(prompt: str) -> str:
    print("\n[LLM_Agent] Generating candidate mathematical bound...")
    # NOTE FOR VIVIAN: Plug your API call to Gemini/Claude here.

    mock_llm_response = '''```python
def llm_candidate_bound(rho_samples):
    p95_rho = percentile(rho_samples, 95.0)
    tail_volatility = var(rho_samples)
    return (p95_rho + (0.1 * tail_volatility)) < 1.0
```'''
    return mock_llm_response


def extract_python_code(llm_response: str) -> str:
    match = re.search(r'```python\s*(.*?)```', llm_response, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    fallback = re.search(r'```\s*(.*?)```', llm_response, re.DOTALL)
    if fallback:
        return fallback.group(1).strip()
    return llm_response.strip()


def start_discovery_loop(
    max_iterations: int = 50,
    cached_rho_samples=None,
    llm_query_fn=None,
    verifier_fn=None,
    sampler_fn=None,
):
    true_lambda = 45.0
    k_true = 0.8
    scale_true = 0.05
    c = 3

    if jax is not None:
        key = jax.random.PRNGKey(42)
        key_arr, key_srv = jax.random.split(key)
        simulated_arrivals = jax.random.poisson(key_arr, true_lambda, shape=(500,))
        U = jax.random.uniform(key_srv, shape=(5000,))
        simulated_service_times = scale_true * jnp.power(-jnp.log(U), 1.0 / k_true)
    else:
        rng = np.random.default_rng(42)
        simulated_arrivals = rng.poisson(true_lambda, size=(500,))
        U = rng.uniform(1e-12, 1.0, size=(5000,))
        simulated_service_times = scale_true * np.power(-np.log(U), 1.0 / k_true)

    query_fn = llm_query_fn or query_llm_agent
    verify_fn = verifier_fn or run_empirical_verification
    sample_fn = sampler_fn or sample_posterior_rho

    # Run NUTS MCMC ONCE on the static dataset and cache posterior rho_samples across iterations.
    if cached_rho_samples is None:
        rho_samples = sample_fn(simulated_arrivals, simulated_service_times, c)
    else:
        rho_samples = jnp.asarray(cached_rho_samples)

    context = """
    You are a theoretical computer scientist. We are trying to find the capacity bound
    for a non-memoryless M/G/c queue with feedback.
    Write a Python function named llm_candidate_bound(rho_samples) that takes
    an array of posterior traffic intensity (rho) samples and returns a boolean True
    if the queue is strictly stable, and False otherwise.
    Use ONLY whitelisted math/array ops (percentile, mean, var, std, max, min, arithmetic,
    comparisons) with NO import statements. Return ONLY code.
    """

    iteration = 1
    converged = False
    verified_code = None

    while iteration <= max_iterations:
        print(f"\n{'='*50}\nDISCOVERY ITERATION: {iteration}\n{'='*50}")

        llm_output = query_fn(context)
        python_code = extract_python_code(llm_output)

        try:
            candidate_func = compile_safe_candidate_bound(python_code)
        except Exception as e:
            print(f"[!] Safe AST Validation Error in LLM output: {e}")
            context = f"Your last code failed safe AST validation with error: {e}. Fix it and return only safe math code without imports."
            iteration += 1
            continue

        print("[System] Executing candidate bound in the Empirical Verifier (cached MCMC posterior)...")
        success = verify_fn(
            simulated_arrivals,
            simulated_service_times,
            c,
            candidate_func,
            cached_rho_samples=rho_samples,
        )

        if success:
            print("\n[***] EMPIRICAL CONVERGENCE ACHIEVED [***]")
            print("The LLM generated a capacity bound that the Verifier could not falsify.")
            print("Verified Code Output:")
            print(python_code)
            converged = True
            verified_code = python_code
            break
        else:
            print("\n[!] Bound Failed. Sending rejection trace back to LLM for mutation.")
            context = f"""
            Your previous function failed the empirical simulation.
            It either returned True when the actual queue saturated >5% of the time,
            or False when the queue was perfectly stable.
            Adjust the tail sensitivity in your calculation.
            Here was your failed code:\n{python_code}\n\nReturn the mutated function.
            """

        iteration += 1

    return {
        "converged": converged,
        "iterations": iteration if converged else max_iterations,
        "code": verified_code,
    }


if __name__ == "__main__":
    start_discovery_loop()
