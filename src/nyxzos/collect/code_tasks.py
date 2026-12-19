"""Generate and isolate-check small, original Python programming tasks."""
from __future__ import annotations

import argparse
import ast
import io
import json
import keyword
import random
import tokenize
from pathlib import Path

_SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "enumerate": enumerate,
    "float": float, "int": int, "len": len, "list": list, "max": max, "min": min,
    "range": range, "round": round, "set": set, "sorted": sorted, "str": str,
    "sum": sum, "tuple": tuple, "zip": zip, "reversed": reversed,
}
_SAFE_METHODS = frozenset({"append", "count", "get", "items", "join", "keys", "lower", "replace",
                           "sort", "split", "startswith", "strip", "upper", "values", "apply", "fromkeys"})
_SAFE_NODES = (
    ast.Module, ast.FunctionDef, ast.ClassDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign,
    ast.If, ast.For, ast.While, ast.Try, ast.ExceptHandler, ast.Pass, ast.Expr, ast.Assert, ast.Compare, ast.BinOp, ast.UnaryOp,
    ast.BoolOp, ast.IfExp, ast.Call, ast.Attribute, ast.Name, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.Subscript, ast.Slice, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension, ast.keyword,
    ast.Load, ast.Store, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or, ast.BitAnd, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt,
    ast.GtE, ast.In, ast.NotIn,
)

_NAME_POOL = (
    "items", "numbers", "payload", "sequence", "record", "entry", "element", "sample",
    "source_text", "collection", "candidate", "current", "output", "accum", "bucket", "letter",
    "word_item", "index_value", "data_set", "input_value", "target", "operand", "member", "piece",
    "group", "answer_value", "counter_value", "first_value", "second_value", "phrase", "message",
    "values_in", "parts", "units", "tokens", "rows", "records", "chars",
)
_DOCSTRINGS = {
    "tr": (
        "Girdide istenen işlemi uygula.", "Sonucu verilen örneklerle tutarlı üret.",
        "Değerleri sırayı ve biçimi koruyarak işle.", "Boş girdileri de doğru ele al.",
        "İşlemi açık ve doğrudan biçimde tamamla.", "Her öğe için aynı kuralı uygula.",
        "Girdi değerlerini güvenli biçimde dönüştür.", "İstenen sonucu tek bir değer olarak döndür.",
        "Küçük girdilerde de doğru sonuç üret.", "Verilen sınır koşullarını dikkate al.",
        "Metin ve sayı örneklerini kurala göre işle.", "Sonucu ek yan etki oluşturmadan döndür.",
    ),
    "en": (
        "Apply the requested operation to the input.", "Return a result consistent with the examples.",
        "Process the values while preserving their order and form.", "Handle empty inputs correctly too.",
        "Complete the operation in a direct way.", "Apply the same rule to every item.",
        "Convert input values safely.", "Return the requested result as one value.",
        "Produce the correct result for small inputs too.", "Respect the given boundary conditions.",
        "Process text and number examples according to the rule.", "Return the result without side effects.",
    ),
}
_EXPLANATIONS = {
    "tr": (
        "Örnekleri de hesaba kat.", "Sınır durumlarını unutma.", "Çıktı türünü koru.",
        "Girdiyi değiştirmeden sonuç üret.", "Boş girdi için de doğru davran.",
        "İstenen kuralı tüm öğelere uygula.", "Sonucu doğrudan döndür.", "Sırayı koruman gereken yerde bozma.",
    ),
    "en": (
        "Include the examples in your reasoning.", "Remember the boundary cases.", "Preserve the output type.",
        "Return a result without mutating the input.", "Handle empty input correctly.",
        "Apply the requested rule to every item.", "Return the result directly.", "Keep order where required.",
    ),
}
_STRUCTURAL_VARIANTS = {
    "list_sum": (
        "def solve(values):\n    total = 0\n    for item in values:\n        total += item\n    return total",
        "def solve(values):\n    return sum(value for value in values)",
    ),
    "list_reverse": (
        "def solve(values):\n    return list(reversed(values))",
        "def solve(values):\n    return [values[i] for i in range(len(values) - 1, -1, -1)]",
    ),
    "list_even_count": (
        "def solve(values):\n    count = 0\n    for value in values:\n        if value % 2 == 0:\n            count += 1\n    return count",
    ),
    "list_unique": ("def solve(values):\n    return list(dict.fromkeys(values))",),
    "list_max": (
        "def solve(values):\n    best = values[0]\n    for item in values[1:]:\n        if item > best:\n            best = item\n    return best",
    ),
    "list_sort": (
        "def solve(values):\n    result = list(values)\n    result.sort()\n    return result",
    ),
    "list_positive_sum": (
        "def solve(values):\n    total = 0\n    for value in values:\n        if value > 0:\n            total += value\n    return total",
    ),
    "list_filter_length": (
        "def solve(data):\n    result = []\n    for text in data[0]:\n        if len(text) > data[1]:\n            result.append(text)\n    return result",
    ),
    "string_word_count": (
        "def solve(text):\n    return sum(1 for word in text.split())",
    ),
    "string_vowel_count": (
        "def solve(text):\n    return sum(1 for ch in text.lower() if ch in 'üuöoiıea')",
        "def solve(text):\n    return sum(1 for ch in text.lower() if ch in 'uıöaeüio')",
        "def solve(text):\n    return sum(1 for ch in text.lower() if ch in 'ioüeaöıu')",
    ),
    "string_remove_spaces": (
        "def solve(text):\n    result = ''\n    for char in text:\n        if char != ' ':\n            result += char\n    return result",
    ),
    "list_filter_even": (
        "def solve(values):\n    result = []\n    for value in values:\n        if value % 2 == 0:\n            result.append(value)\n    return result",
    ),
    "list_sort_desc": (
        "def solve(values):\n    return sorted(values)[::-1]",
    ),
    "dict_count_prefix": (
        "def solve(data):\n    mapping, prefix = data\n    count = 0\n    for key in mapping:\n        if key.startswith(prefix):\n            count += 1\n    return count",
    ),
    "class_sum": (
        "def solve(values):\n    class Summer:\n        def apply(self, items):\n            total = 0\n            for item in items:\n                total += item\n            return total\n    return Summer().apply(values)",
    ),
    "number_even": (
        "def solve(number):\n    return number // 2 * 2 == number",
        "def solve(number):\n    return number & 1 == 0",
    ),
}


def _vary_solution(family: str, source: str, variant_index: int, language: str) -> str:
    """Add deterministic identifier/docstring variation and rotate equivalent safe implementations."""
    alternatives = _STRUCTURAL_VARIANTS.get(family, ())
    if alternatives:
        source = alternatives[variant_index % (len(alternatives) + 1) - 1] if variant_index % (len(alternatives) + 1) else source
    tree = ast.parse(source)
    ordered_names: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.arg) and node.arg != "self":
            ordered_names.append((node.lineno, node.col_offset, node.arg))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            ordered_names.append((node.lineno, node.col_offset, node.id))
    bound_names = []
    for _, _, name in sorted(ordered_names):
        if name not in bound_names:
            bound_names.append(name)
    original_names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | set(bound_names)
    reserved = original_names | set(_SAFE_BUILTINS) | set(keyword.kwlist) | {"solve", "self", "ValueError"}
    replacements: dict[str, str] = {}
    used = set(reserved)
    for ordinal, name in enumerate(bound_names):
        start = (variant_index * 7 + ordinal * 11) % len(_NAME_POOL)
        for offset in range(len(_NAME_POOL)):
            candidate = _NAME_POOL[(start + offset) % len(_NAME_POOL)]
            if candidate not in used:
                replacements[name] = candidate
                used.add(candidate)
                break
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    renamed = [token._replace(string=replacements.get(token.string, token.string))
               if token.type == tokenize.NAME else token for token in tokens]
    source = tokenize.untokenize(renamed)
    first, newline, rest = source.partition("\n")
    docs = _DOCSTRINGS[language]
    doc = docs[(variant_index // len(_NAME_POOL)) % len(docs)]
    return first + newline + "    " + repr(doc) + "\n" + rest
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
    class_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    for node in ast.walk(tree):
        if not isinstance(node, _SAFE_NODES):
            return f"disallowed syntax: {type(node).__name__}"
        if isinstance(node, ast.ClassDef) and (node.bases or node.decorator_list or node.keywords):
            return "class inheritance, decorators and keywords are not allowed"
        if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id in {"open", "eval", "exec", "compile"}):
            return f"disallowed name: {node.id}"
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id not in _SAFE_BUILTINS and node.func.id != "solve" and node.func.id not in class_names:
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
    """Allow-list task syntax, then run its solution/tests through the shared pyrun sandbox."""
    solution, tests = task.get("solution"), task.get("tests")
    if not isinstance(solution, str) or not isinstance(tests, str):
        return False, "solution/tests must be strings"
    for source, is_solution in ((solution, True), (tests, False)):
        problem = _validate_source(source, solution=is_solution)
        if problem:
            return False, problem
    from nyxzos.tools.pyrun import run_python

    result = run_python(solution, tests, timeout=timeout)
    if result["timed_out"]:
        return False, "timeout"
    if not result["ok"]:
        detail = str(result["stderr"]).strip() or f"child exit={result['returncode']}"
        return False, detail[:500]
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
        ("string_vowel_count", "Metindeki Türkçe sesli harflerin sayısını döndür.", "Count Turkish vowel letters in the text.",
         "def solve(text):\n    return sum(1 for ch in text.lower() if ch in 'aeıioöuü')"),
        ("string_remove_spaces", "Metindeki normal boşlukları kaldır.", "Remove ordinary spaces from the text.",
         "def solve(text):\n    return text.replace(' ', '')"),
        ("string_initials", "Sözcüklerin ilk harflerini büyük yazıp birleştir.", "Join the uppercase first letter of each word.",
         "def solve(text):\n    result = []\n    for word in text.split():\n        result.append(word[0].upper())\n    return ''.join(result)"),
        ("list_filter_even", "Listedeki çift sayıları sırayı koruyarak döndür.", "Return even numbers while preserving order.",
         "def solve(values):\n    return [value for value in values if value % 2 == 0]"),
        ("list_sort_desc", "Sayıları azalan sırada döndür.", "Return numbers in descending order.",
         "def solve(values):\n    return sorted(values, reverse=True)"),
        ("list_filter_range", "Alt ve üst sınırlar dahil aralıktaki sayıları döndür.", "Return numbers inside the inclusive bounds.",
         "def solve(data):\n    values, low, high = data\n    return [value for value in values if low <= value <= high]"),
        ("dict_count_prefix", "Anahtarı verilen önekle başlayan kayıtların sayısını döndür.", "Count keys that start with the given prefix.",
         "def solve(data):\n    mapping, prefix = data\n    return sum(1 for key in mapping if key.startswith(prefix))"),
        ("recursion_sum", "Liste toplamını özyinelemeli hesapla.", "Compute the list sum recursively.",
         "def solve(values):\n    if not values:\n        return 0\n    return values[0] + solve(values[1:])"),
        ("class_sum", "Basit bir sınıfın apply metoduyla listedeki sayıları topla.", "Use a simple class method to sum the numbers.",
         "def solve(values):\n    class Summer:\n        def apply(self, items):\n            return sum(items)\n    return Summer().apply(values)"),
        ("exception_int", "Metni tam sayıya çevir; geçersizse sıfır döndür.", "Convert text to an integer; return zero when invalid.",
         "def solve(text):\n    try:\n        return int(text)\n    except ValueError:\n        return 0"),
    )


def _make_task(index: int, seed: int) -> dict[str, str]:
    rng = random.Random(seed * 1_000_003 + index * 97)
    specs = _family_specs()
    family, tr, en, solution = specs[index % len(specs)]
    i = index // len(specs)
    values = [rng.randint(-9, 25) for _ in range(5)]
    if family == "list_sum": cases = [(values[:3], sum(values[:3])), (values[2:], sum(values[2:])), ([], 0)]
    elif family == "list_reverse": cases = [(values[:4], values[:4][::-1]), ([], []), ([7], [7])]
    elif family == "list_even_count": cases = [(values, sum(x % 2 == 0 for x in values)), ([], 0), ([-1, 2], 1)]
    elif family == "list_unique":
        arg = [values[0], values[1], values[0], values[2]]
        expected = [values[0]] + ([] if values[1] == values[0] else [values[1]])
        if values[2] not in expected: expected.append(values[2])
        cases = [(arg, expected), ([], []), ([values[0]], [values[0]])]
    elif family == "list_max": cases = [(values, max(values)), (values[:1], values[0]), ([-7, -2, -9], -2)]
    elif family == "list_sort": cases = [(values, sorted(values)), ([], []), ([3, 1, 2], [1, 2, 3])]
    elif family == "list_positive_sum": cases = [(values, sum(x for x in values if x > 0)), ([], 0), ([-3, -1], 0)]
    elif family == "list_pair_sums":
        pairs = [[values[0], values[1]], [values[2], values[3]]]; cases = [(pairs, [sum(x) for x in pairs]), ([], []), ([[2, 4]], [6])]
    elif family == "dict_sum":
        d = {"a": values[0], "b": values[1]}; cases = [(d, sum(d.values())), ({}, 0), ({"z": 4}, 4)]
    elif family == "dict_default":
        d = {"a": values[0]}; cases = [([d, "a"], values[0]), ([d, "missing"], 0), ([{}, "none"], 0)]
    elif family == "dict_merge_sum":
        a, b = {"a": values[0], "b": values[1]}, {"a": values[2], "c": values[3]}
        cases = [([a, b], {"a": a["a"] + b["a"], "b": a["b"], "c": b["c"]}), ([{}, {}], {}), ([{"a": 1}, {"b": 2}], {"a": 1, "b": 2})]
    elif family == "dict_invert":
        d = {"a": values[0], "b": values[1]}; cases = [(d, {v: k for k, v in d.items()}), ({}, {}), ({"x": 7}, {7: "x"})]
    elif family == "dict_value_count":
        d = {"a": values[0], "b": values[1], "c": values[0]}; cases = [(d, len(set(d.values()))), ({"x": 1, "y": 1}, 1), ({"x": 1, "y": 2}, 2)]
    elif family == "dict_frequency":
        words = ["elma", "armut", "elma"]; cases = [(words, {"elma": 2, "armut": 1}), ([], {}), (["a", "b", "a"], {"a": 2, "b": 1})]
    elif family == "string_lower": cases = [("MerHaBa NYXZOS", "merhaba nyxzos"), ("Kedi", "kedi"), ("", "")]
    elif family == "string_word_count": cases = [("  iki\t küçük   sözcük ", 3), ("", 0), ("tek kelime", 2)]
    elif family == "string_trim": cases = [("  selam  ", "selam"), ("NYX", "NYX"), (" \t ", "")]
    elif family == "string_char_count": cases = [(["banana", "a"], 3), (["banana", "z"], 0), (["", "a"], 0)]
    elif family == "string_replace": cases = [(["kedi köpek kedi", "kedi", "kuş"], "kuş köpek kuş"), (["abc", "z", "x"], "abc"), (["", "a", "b"], "")]
    elif family == "string_join": cases = [(["NYX", "zos"], "NYX zos"), ([], ""), (["tek"], "tek")]
    elif family == "string_palindrome": cases = [("Ada", True), ("Python", False), ("", True)]
    elif family == "number_even": cases = [(values[0], values[0] % 2 == 0), (0, True), (3, False)]
    elif family == "number_factorial":
        n = rng.randint(0, 7); f = 1
        for k in range(2, n + 1): f *= k
        cases = [(n, f), (0, 1), (1, 1)]
    elif family == "number_digit_sum":
        n = rng.randint(1, 99_999); cases = [(n, sum(int(c) for c in str(n))), (7, 7), (90, 9)]
    elif family == "number_clamp":
        lo, hi = sorted((values[0], values[1])); x = values[2]
        cases = [([x, lo, hi], min(max(x, lo), hi)), ([lo - 5, lo, hi], lo), ([hi + 5, lo, hi], hi)]
    elif family == "number_gcd":
        a, b = rng.randint(1, 80), rng.randint(1, 80); aa, bb = a, b
        while bb: aa, bb = bb, aa % bb
        cases = [([a, b], aa), ([12, 12], 12), ([18, 24], 6)]
    elif family == "list_running_total":
        arr = values[:4]; total = 0; out = []
        for x in arr: total += x; out.append(total)
        cases = [(arr, out), ([], []), ([2], [2])]
    elif family == "dict_keys_sorted":
        d = {"z": 1, "a": 2, "m": 3}; cases = [(d, ["a", "m", "z"]), ({}, []), ({"x": 1}, ["x"])]
    elif family == "list_flatten_one":
        arr = [[values[0], values[1]], [], [values[2]]]; cases = [(arr, [values[0], values[1], values[2]]), ([], []), ([[], [1]], [1])]
    elif family == "list_filter_length":
        arr, threshold = ["at", "kalem", "kitap", "su"], 3
        cases = [([arr, threshold], ["kalem", "kitap"]), ([[], 2], []), ([['x', 'long'], 1], ['long'])]
    elif family == "string_vowel_count": cases = [("Türkçe", 2), ("NYXZOS", 1), ("", 0)]
    elif family == "string_remove_spaces": cases = [("iki kelime", "ikikelime"), ("  x  y ", "xy"), ("tek", "tek")]
    elif family == "string_initials": cases = [("ankara izmir", "AI"), ("NYX ZOS", "NZ"), ("", "")]
    elif family == "list_filter_even": cases = [([1, 2, 4, 7], [2, 4]), ([-4, -3, 0], [-4, 0]), ([], [])]
    elif family == "list_sort_desc": cases = [([1, 5, 2], [5, 2, 1]), ([], []), ([3, 3, -1], [3, 3, -1])]
    elif family == "list_filter_range": cases = [([[1, 2, 3, 4], 2, 3], [2, 3]), ([[-2, 0, 8], -2, 0], [-2, 0]), ([[1, 2], 3, 4], [])]
    elif family == "dict_count_prefix": cases = [([{"ar": 1, "as": 2, "ba": 3}, "a"], 2), ([{"x": 0}, "z"], 0), ([{}, ""], 0)]
    elif family == "recursion_sum": cases = [([1, 2, 3], 6), ([], 0), ([-4, 2, 7], 5)]
    elif family == "class_sum": cases = [([1, 2, 3], 6), ([], 0), ([-2, 5], 3)]
    elif family == "exception_int": cases = [("12", 12), ("hatalı", 0), ("0", 0)]
    else:
        raise ValueError(f"test vakası yazılmamış görev ailesi: {family}")
    variant_index = index // len(specs)
    language = "tr" if variant_index % 2 == 0 else "en"
    instruction = tr if language == "tr" else en
    explanation = _EXPLANATIONS[language][(variant_index // 2) % len(_EXPLANATIONS[language])]
    instruction = f"{instruction} {explanation}"
    solution = _vary_solution(family, solution, variant_index, language)
    family_split = _family_split_map(seed)[family]
    in_family_validation = family_split == "train" and variant_index % 10 == 0
    # Keep `split` family-only (train/dev/test) for existing recipe consumers.
    # The architecture/evaluation path can additionally select unseen variants
    # from the train families through `variant_holdout`.
    return {"instruction": instruction, "solution": solution, "tests": _case_tests(cases),
            "family_id": family, "split": family_split, "family_split": family_split,
            "variant_holdout": in_family_validation,
            "variant_split": "in_family_val" if in_family_validation else "train",
            "variant_index": str(variant_index), "variant_id": f"{family}:{variant_index}",
            "origin": "programatik"}


def _family_split_map(seed: int) -> dict[str, str]:
    """Assign whole task families to a deterministic 80/10/10 train/dev/test split."""
    families = [spec[0] for spec in _family_specs()]
    random.Random(seed).shuffle(families)
    train_end = max(1, int(len(families) * 0.8))
    dev_end = max(train_end + 1, int(len(families) * 0.9)) if len(families) > 2 else train_end
    return {family: "train" if i < train_end else "dev" if i < dev_end else "test"
            for i, family in enumerate(families)}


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


def diversity_report(tasks: list[dict[str, str]], *, target_unique_ratio: float = 0.8) -> dict[str, object]:
    solutions = [task["solution"] for task in tasks]
    unique = len(set(solutions))
    total = len(solutions)
    ratio = unique / total if total else 0.0
    return {
        "examples": total,
        "unique_solution_texts": unique,
        "unique_solution_ratio": ratio,
        "target_unique_solution_ratio": target_unique_ratio,
        "target_met": ratio >= target_unique_ratio,
        "family_heldout_examples": sum(task.get("family_split") in {"dev", "test"} for task in tasks),
        "family_heldout_dev_examples": sum(task.get("family_split") == "dev" for task in tasks),
        "family_heldout_test_examples": sum(task.get("family_split") == "test" for task in tasks),
        "in_family_validation_examples": sum(bool(task.get("variant_holdout")) for task in tasks),
        "family_count": len({task.get("family_id") for task in tasks}),
        "warning": "Metin benzersizliği davranışsal çeşitlilikle aynı şey değildir; her örnek testten geçer.",
    }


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
    rows = [json.loads(line) for line in args.out.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(json.dumps({"written": count, "out": str(args.out), "seed": args.seed,
                      "diversity": diversity_report(rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
