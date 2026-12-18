"""Generate and isolate-check small, original Python programming tasks."""
from __future__ import annotations

import argparse
import ast
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

_SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "enumerate": enumerate,
    "float": float, "int": int, "len": len, "list": list, "max": max, "min": min,
    "range": range, "round": round, "set": set, "sorted": sorted, "str": str,
    "sum": sum, "tuple": tuple, "zip": zip,
}
_SAFE_METHODS = frozenset({"append", "count", "get", "items", "join", "keys", "lower", "replace",
                           "sort", "split", "startswith", "strip", "upper", "values"})
_SAFE_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign,
    ast.If, ast.For, ast.While, ast.Pass, ast.Expr, ast.Assert, ast.Compare, ast.BinOp, ast.UnaryOp,
    ast.BoolOp, ast.IfExp, ast.Call, ast.Name, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.Subscript, ast.Slice, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension, ast.keyword,
    ast.Load, ast.Store, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt,
    ast.GtE, ast.In, ast.NotIn,
)
_RUNNER = r'''import json, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
except (ImportError, AttributeError, OSError, ValueError):
    pass
payload = json.loads(sys.stdin.read())
safe = {"abs":abs,"all":all,"any":any,"bool":bool,"dict":dict,"enumerate":enumerate,
        "float":float,"int":int,"len":len,"list":list,"max":max,"min":min,"range":range,
        "round":round,"set":set,"sorted":sorted,"str":str,"sum":sum,"tuple":tuple,"zip":zip}
scope = {"__builtins__": safe}
exec(compile(payload["solution"], "<solution>", "exec"), scope, scope)
exec(compile(payload["tests"], "<tests>", "exec"), scope, scope)
sys.stdout.write("OK")
'''


def _validate_source(source: str, *, solution: bool) -> str | None:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        return f"syntax: {exc}"
    if solution:
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != "solve":
            return "solution must define only solve(...)"
        fn = tree.body[0]
        if fn.decorator_list or fn.returns is not None or any(a.annotation is not None for a in fn.args.args):
            return "annotations and decorators are not allowed"
        if fn.args.defaults or fn.args.kw_defaults or fn.args.vararg or fn.args.kwarg:
            return "default and variadic arguments are not allowed"
    elif any(not isinstance(stmt, ast.Assert) for stmt in tree.body):
        return "tests may contain assert statements only"
    for node in ast.walk(tree):
        if not isinstance(node, _SAFE_NODES):
            return f"disallowed syntax: {type(node).__name__}"
        if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id in {"open", "eval", "exec", "compile"}):
            return f"disallowed name: {node.id}"
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id not in _SAFE_BUILTINS and node.func.id != "solve":
                return f"disallowed call: {node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr not in _SAFE_METHODS:
                return f"disallowed method: {node.func.attr}"
            if not isinstance(node.func, (ast.Name, ast.Attribute)):
                return "disallowed call target"
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr not in _SAFE_METHODS):
            return f"disallowed attribute: {node.attr}"
        if isinstance(node, ast.keyword) and node.arg is None:
            return "keyword expansion is not allowed"
    return None


def verify_task(task: dict, *, timeout: float = 2.0) -> tuple[bool, str]:
    """Run only allow-listed Python syntax in a fresh isolated interpreter and temp cwd."""
    solution, tests = task.get("solution"), task.get("tests")
    if not isinstance(solution, str) or not isinstance(tests, str):
        return False, "solution/tests must be strings"
    for source, is_solution in ((solution, True), (tests, False)):
        problem = _validate_source(source, solution=is_solution)
        if problem:
            return False, problem
    payload = json.dumps({"solution": solution, "tests": tests}, ensure_ascii=False)
    try:
        with tempfile.TemporaryDirectory(prefix="nyxzos-code-task-") as cwd:
            completed = subprocess.run(
                [sys.executable, "-I", "-c", _RUNNER], input=payload, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd,
                env={"PATH": sys.executable.rsplit("/", 1)[0]}, timeout=timeout, check=False,
            )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if completed.returncode != 0 or completed.stdout != "OK":
        return False, (completed.stderr.strip() or f"child exit={completed.returncode}")[:500]
    return True, "ok"


def _case_tests(cases: list[tuple[object, object]]) -> str:
    return "\n".join(f"assert solve({arg!r}) == {expected!r}" for arg, expected in cases)


def _family_specs():
    return (
        ("list_sum", "Toplamı döndüren bir `solve` fonksiyonu yaz.", "Write `solve` to return the list sum.",
         "def solve(values):\n    return sum(values)"),
        ("list_reverse", "Listeyi yeni bir liste olarak ters sırada döndür.", "Return a new list in reverse order.",
         "def solve(values):\n    return values[::-1]"),
        ("list_even_count", "Listedeki çift sayıların sayısını döndür.", "Return the count of even numbers.",
         "def solve(values):\n    return sum(1 for value in values if value % 2 == 0)"),
        ("list_unique", "Tekrarları kaldır, ilk görülme sırasını koru.", "Remove duplicates while preserving first-seen order.",
         "def solve(values):\n    result = []\n    for value in values:\n        if value not in result:\n            result.append(value)\n    return result"),
        ("list_max", "Boş olmayan listedeki en büyük sayıyı döndür.", "Return the largest number in a non-empty list.",
         "def solve(values):\n    return max(values)"),
        ("list_sort", "Sayıları artan sırada döndür.", "Return the numbers in ascending order.",
         "def solve(values):\n    return sorted(values)"),
        ("list_positive_sum", "Sadece pozitif elemanların toplamını döndür.", "Return the sum of positive elements only.",
         "def solve(values):\n    return sum(value for value in values if value > 0)"),
        ("list_pair_sums", "İkişerli sayı çiftlerinin toplamlarını döndür.", "Return the sum of each two-number pair.",
         "def solve(pairs):\n    return [pair[0] + pair[1] for pair in pairs]"),
        ("dict_sum", "Sözlükteki sayısal değerlerin toplamını döndür.", "Return the sum of numeric dictionary values.",
         "def solve(values):\n    return sum(values.values())"),
        ("dict_default", "Anahtar yoksa sıfır döndür.", "Return zero when the key is missing.",
         "def solve(data):\n    return data[0].get(data[1], 0)"),
        ("dict_merge_sum", "İki sözlüğü birleştir; ortak anahtarların değerlerini topla.", "Merge two dictionaries, summing shared keys.",
         "def solve(data):\n    result = dict(data[0])\n    for key, value in data[1].items():\n        result[key] = result.get(key, 0) + value\n    return result"),
        ("dict_invert", "Anahtarları değer, değerleri anahtar yap.", "Invert a dictionary with unique values.",
         "def solve(data):\n    return {value: key for key, value in data.items()}"),
        ("dict_value_count", "Sözlük değerlerinin kaç farklı değer içerdiğini döndür.", "Count distinct dictionary values.",
         "def solve(data):\n    return len(set(data.values()))"),
        ("dict_frequency", "Metin listesinden sözcük frekans sözlüğü üret.", "Build a word-frequency dictionary from a list.",
         "def solve(words):\n    result = {}\n    for word in words:\n        result[word] = result.get(word, 0) + 1\n    return result"),
        ("string_lower", "Metni küçük harfe çevir.", "Convert the text to lowercase.",
         "def solve(text):\n    return text.lower()"),
        ("string_word_count", "Boşluklara göre sözcük sayısını döndür.", "Return the whitespace-separated word count.",
         "def solve(text):\n    return len(text.split())"),
        ("string_trim", "Baş ve sondaki boşlukları kaldır.", "Strip whitespace from both ends.",
         "def solve(text):\n    return text.strip()"),
        ("string_char_count", "İkinci öğedeki karakterin ilk öğedeki sayısını döndür.", "Count the second string's character in the first.",
         "def solve(data):\n    return data[0].count(data[1])"),
        ("string_replace", "İlk metindeki eski parçayı yenisiyle değiştir.", "Replace the old substring with the new one.",
         "def solve(data):\n    return data[0].replace(data[1], data[2])"),
        ("string_join", "Sözcükleri araya tek boşluk koyarak birleştir.", "Join words with one space between them.",
         "def solve(words):\n    return ' '.join(words)"),
        ("string_palindrome", "Metin büyük-küçük harf duyarsız palindromsa True döndür.", "Return True if text is a case-insensitive palindrome.",
         "def solve(text):\n    normalized = text.lower()\n    return normalized == normalized[::-1]"),
        ("number_even", "Sayı çiftse True döndür.", "Return True when the integer is even.",
         "def solve(number):\n    return number % 2 == 0"),
        ("number_factorial", "Negatif olmayan sayının faktöriyelini döndür.", "Return the factorial of a non-negative integer.",
         "def solve(number):\n    result = 1\n    for value in range(2, number + 1):\n        result *= value\n    return result"),
        ("number_digit_sum", "Pozitif tam sayının basamakları toplamını döndür.", "Return the sum of a positive integer's digits.",
         "def solve(number):\n    total = 0\n    while number:\n        total += number % 10\n        number //= 10\n    return total"),
        ("number_clamp", "Sayıyı verilen alt ve üst sınırlar içinde tut.", "Clamp the number between its lower and upper bounds.",
         "def solve(data):\n    return min(max(data[0], data[1]), data[2])"),
        ("number_gcd", "İki pozitif sayının EBOB'unu döndür.", "Return the greatest common divisor of two positive integers.",
         "def solve(data):\n    a, b = data\n    while b:\n        a, b = b, a % b\n    return a"),
        ("list_running_total", "Kümülatif toplam listesini döndür.", "Return the running totals of a list.",
         "def solve(values):\n    result = []\n    total = 0\n    for value in values:\n        total += value\n        result.append(total)\n    return result"),
        ("dict_keys_sorted", "Sözlük anahtarlarını alfabetik sırada döndür.", "Return dictionary keys in sorted order.",
         "def solve(data):\n    return sorted(data.keys())"),
        ("list_flatten_one", "İç içe iki seviyeli sayı listesini tek listeye indir.", "Flatten a two-level nested list of numbers.",
         "def solve(values):\n    return [item for group in values for item in group]"),
        ("list_filter_length", "Uzunluğu eşikten büyük dizgileri döndür.", "Return strings whose length exceeds the threshold.",
         "def solve(data):\n    return [text for text in data[0] if len(text) > data[1]]"),
    )


def _make_task(index: int, seed: int) -> dict[str, str]:
    rng = random.Random(seed * 1_000_003 + index * 97)
    specs = _family_specs()
    family, tr, en, solution = specs[index % len(specs)]
    i = index // len(specs)
    values = [rng.randint(-9, 25) for _ in range(5)]
    if family == "list_sum": cases = [(values[:3], sum(values[:3])), (values[2:], sum(values[2:]))]
    elif family == "list_reverse": cases = [(values[:4], values[:4][::-1]), ([], [])]
    elif family == "list_even_count": cases = [(values, sum(x % 2 == 0 for x in values)), ([], 0)]
    elif family == "list_unique":
        arg = [values[0], values[1], values[0], values[2]]
        expected = [values[0]] + ([] if values[1] == values[0] else [values[1]])
        if values[2] not in expected: expected.append(values[2])
        cases = [(arg, expected)]
    elif family == "list_max": cases = [(values, max(values)), (values[:1], values[0])]
    elif family == "list_sort": cases = [(values, sorted(values)), ([], [])]
    elif family == "list_positive_sum": cases = [(values, sum(x for x in values if x > 0))]
    elif family == "list_pair_sums":
        pairs = [[values[0], values[1]], [values[2], values[3]]]; cases = [(pairs, [sum(x) for x in pairs])]
    elif family == "dict_sum":
        d = {"a": values[0], "b": values[1]}; cases = [(d, sum(d.values()))]
    elif family == "dict_default":
        d = {"a": values[0]}; cases = [([d, "a"], values[0]), ([d, "missing"], 0)]
    elif family == "dict_merge_sum":
        a, b = {"a": values[0], "b": values[1]}, {"a": values[2], "c": values[3]}
        cases = [([a, b], {"a": a["a"] + b["a"], "b": a["b"], "c": b["c"]})]
    elif family == "dict_invert":
        d = {"a": values[0], "b": values[1]}; cases = [(d, {v: k for k, v in d.items()})]
    elif family == "dict_value_count":
        d = {"a": values[0], "b": values[1], "c": values[0]}; cases = [(d, len(set(d.values())))]
    elif family == "dict_frequency":
        words = ["elma", "armut", "elma"]; cases = [(words, {"elma": 2, "armut": 1})]
    elif family == "string_lower": cases = [("MerHaBa NYXZOS", "merhaba nyxzos")]
    elif family == "string_word_count": cases = [("  iki\t küçük   sözcük ", 4), ("", 0)]
    elif family == "string_trim": cases = [("  selam  ", "selam")]
    elif family == "string_char_count": cases = [(["banana", "a"], 3)]
    elif family == "string_replace": cases = [(["kedi köpek kedi", "kedi", "kuş"], "kuş köpek kuş")]
    elif family == "string_join": cases = [(["NYX", "zos"], "NYX zos"), ([], "")]
    elif family == "string_palindrome": cases = [("Ada", True), ("Python", False)]
    elif family == "number_even": cases = [(values[0], values[0] % 2 == 0), (0, True)]
    elif family == "number_factorial":
        n = rng.randint(0, 7); f = 1
        for k in range(2, n + 1): f *= k
        cases = [(n, f), (0, 1)]
    elif family == "number_digit_sum":
        n = rng.randint(1, 99_999); cases = [(n, sum(int(c) for c in str(n))), (7, 7)]
    elif family == "number_clamp":
        lo, hi = sorted((values[0], values[1])); x = values[2]
        cases = [([x, lo, hi], min(max(x, lo), hi))]
    elif family == "number_gcd":
        a, b = rng.randint(1, 80), rng.randint(1, 80); aa, bb = a, b
        while bb: aa, bb = bb, aa % bb
        cases = [([a, b], aa)]
    elif family == "list_running_total":
        arr = values[:4]; total = 0; out = []
        for x in arr: total += x; out.append(total)
        cases = [(arr, out), ([], [])]
    elif family == "dict_keys_sorted":
        d = {"z": 1, "a": 2, "m": 3}; cases = [(d, ["a", "m", "z"])]
    elif family == "list_flatten_one":
        arr = [[values[0], values[1]], [], [values[2]]]; cases = [(arr, [values[0], values[1], values[2]])]
    else:
        arr, threshold = ["at", "kalem", "kitap", "su"], 3
        cases = [([arr, threshold], ["kalem", "kitap"])]
    language = "tr" if (index // len(specs)) % 2 == 0 else "en"
    instruction = tr if language == "tr" else en
    return {"instruction": instruction, "solution": solution, "tests": _case_tests(cases),
            "family_id": family, "origin": "programatik"}


def generate_tasks(n: int = 3000, seed: int = 21, *, timeout: float = 2.0) -> list[dict[str, str]]:
    if n < 0:
        raise ValueError("n negatif olamaz")
    tasks: list[dict[str, str]] = []
    candidate = 0
    max_candidates = max(n * 3, n)
    while len(tasks) < n and candidate < max_candidates:
        task = _make_task(candidate, seed)
        valid, _ = verify_task(task, timeout=timeout)
        if valid:
            tasks.append(task)
        candidate += 1
    if len(tasks) != n:
        raise RuntimeError(f"{n} doğrulanmış görev üretilemedi; yalnız {len(tasks)} görev geçti")
    return tasks


def write_jsonl(out: str | Path, n: int = 3000, seed: int = 21, *, timeout: float = 2.0) -> int:
    tasks = generate_tasks(n=n, seed=seed, timeout=timeout)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for task in tasks:
            fh.write(json.dumps(task, ensure_ascii=False) + "\n")
    return len(tasks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Özgün, test edilmiş küçük Python görevleri üret")
    parser.add_argument("--n", type=int, default=3000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=21)
    args = parser.parse_args(argv)
    count = write_jsonl(args.out, n=args.n, seed=args.seed)
    print(json.dumps({"written": count, "out": str(args.out), "seed": args.seed}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
