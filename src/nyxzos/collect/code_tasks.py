"""Generate and isolate-check small, original Python programming tasks."""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import keyword
import random
import re
import tokenize
from pathlib import Path


def _task_words(text: str) -> set[str]:
    return {word.casefold() for word in re.findall(r"[a-zA-Z0-9_çğıöşüÇĞİÖŞÜ]+", text)}


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _code_structure(solution: str) -> tuple[set[str], set[str]]:
    """Return AST node-shape and named primitive-skill features for a solve function."""
    try:
        tree = ast.parse(solution)
    except (SyntaxError, TypeError):
        return set(), set()
    nodes = list(ast.walk(tree))
    # A set of node classes alone makes unrelated one-function programs look alike.
    # Include operation/call details while keeping variable names and constants abstract.
    types = {"node:" + type(node).__name__ for node in nodes}
    for node in nodes:
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                types.add("call:" + node.func.id)
            elif isinstance(node.func, ast.Attribute):
                types.add("method:" + node.func.attr)
        elif isinstance(node, (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare)):
            ops = node.ops if isinstance(node, ast.Compare) else [node.op]
            types.update("operator:" + type(op).__name__ for op in ops)
    skills: set[str] = set()
    if any(isinstance(node, (ast.For, ast.While)) for node in nodes): skills.add("dongu")
    if any(isinstance(node, (ast.If, ast.IfExp)) for node in nodes): skills.add("kosul")
    if any(isinstance(node, ast.FunctionDef) and any(isinstance(child, ast.Call) and
           isinstance(child.func, ast.Name) and child.func.id == node.name for child in ast.walk(node))
           for node in nodes): skills.add("oyku")
    if any(isinstance(node, (ast.Dict, ast.DictComp)) for node in nodes) or any(
            isinstance(node, ast.Attribute) and node.attr in {"get", "items", "keys", "values"} for node in nodes):
        skills.add("sozluk")
    if any(isinstance(node, (ast.List, ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.Subscript, ast.Slice))
           for node in nodes) or any(isinstance(node, ast.Attribute) and node.attr in {"append", "extend"}
                                     for node in nodes): skills.add("liste")
    if any(isinstance(node, ast.Try) for node in nodes): skills.add("hata_yakalama")
    if any(isinstance(node, ast.ClassDef) for node in nodes): skills.add("sinif")
    if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in
           {"sum", "len", "count", "max", "min"} for node in nodes): skills.add("sayma_toplama")
    if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in
           {"sorted", "reversed"} or isinstance(node, ast.Attribute) and node.attr == "sort" for node in nodes):
        skills.add("sirala_dondur")
    if any(isinstance(node, ast.BinOp) for node in nodes): skills.add("aritmetik")
    if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in
           {"lower", "upper", "strip", "split", "join", "replace", "startswith"} for node in nodes):
        skills.add("dizgi")
    return types, skills


def family_novelty_report(train_tasks: list[dict], test_tasks: list[dict], *,
                          structural_threshold: float = 0.7) -> dict:
    """Quantify family-heldout lexical/AST distance and primitive coverage.

    A test family is ``kolay_transfer`` when its closest training example has AST-node
    Jaccard >= the configured threshold; other families are reported as ``gercekten_yeni``.
    This is a descriptive split diagnostic, not a model score.
    """
    if not 0 <= structural_threshold <= 1:
        raise ValueError("structural_threshold [0,1] aralığında olmalı")
    train_by: dict[str, list[dict]] = {}
    test_by: dict[str, list[dict]] = {}
    for task in train_tasks:
        train_by.setdefault(str(task.get("family_id", "bilinmiyor")), []).append(task)
    for task in test_tasks:
        test_by.setdefault(str(task.get("family_id", "bilinmiyor")), []).append(task)
    train_primitive_union = set()
    train_family_primitives: dict[str, set[str]] = {}
    train_examples = []
    for family, tasks in train_by.items():
        train_family_primitives[family] = set()
        for task in tasks:
            node_shape, skills = _code_structure(str(task.get("solution", "")))
            train_primitive_union.update(skills)
            train_family_primitives[family].update(skills)
            train_examples.append((family, task, node_shape, skills, _task_words(str(task.get("instruction", "")))))
    family_rows = []
    for family, tasks in sorted(test_by.items()):
        test_features = [_code_structure(str(task.get("solution", ""))) for task in tasks]
        test_skills = set().union(*(skills for _, skills in test_features)) if test_features else set()
        nearest = None
        for task, (test_shape, _) in zip(tasks, test_features):
            words = _task_words(str(task.get("instruction", "")))
            for train_family, train_task, train_shape, train_skills, train_words in train_examples:
                lexical = _jaccard(words, train_words)
                structure = _jaccard(test_shape, train_shape)
                score = (lexical + structure) / 2
                candidate = {"family_id": train_family, "similarity": score,
                             "instruction_word_overlap": lexical, "ast_structure_similarity": structure,
                             "primitive_similarity": _jaccard(set().union(*(x[1] for x in test_features)), train_skills)}
                if nearest is None or candidate["similarity"] > nearest["similarity"]:
                    nearest = candidate
        covered = sorted(test_skills & train_primitive_union)
        missing = sorted(test_skills - train_primitive_union)
        single_family_covers = any(test_skills <= skills for skills in train_family_primitives.values())
        easy = bool(nearest and nearest["ast_structure_similarity"] >= structural_threshold)
        family_rows.append({"family_id": family, "examples": len(tasks), "primitives": sorted(test_skills),
                            "covered_primitives": covered, "unseen_primitives": missing,
                            "all_primitives_covered": not missing,
                            "single_training_family_covers_all": single_family_covers,
                            "composition_only": not missing and not single_family_covers,
                            "nearest_training_family": nearest,
                            "subset": "kolay_transfer" if easy else "gercekten_yeni"})
    easy_n = sum(row["subset"] == "kolay_transfer" for row in family_rows)
    return {"definition": {"easy_transfer": "nearest AST node-type Jaccard >= threshold",
                           "threshold": structural_threshold, "source": "task instruction + reference solution AST",
                           "model_score": False},
            "training_families": len(train_by), "test_families": len(test_by),
            "easy_transfer_families": easy_n, "genuinely_new_families": len(family_rows) - easy_n,
            "composition_only_families": sum(row["composition_only"] for row in family_rows),
            "primitive_coverage_pct": (100 * sum(row["all_primitives_covered"] for row in family_rows) /
                                       len(family_rows) if family_rows else None),
            "training_family_primitives": [{"family_id": family, "primitives": sorted(skills)}
                                           for family, skills in sorted(train_family_primitives.items())],
            "families": family_rows}

_SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "enumerate": enumerate,
    "float": float, "int": int, "len": len, "list": list, "max": max, "min": min,
    "range": range, "round": round, "set": set, "sorted": sorted, "str": str,
    "sum": sum, "tuple": tuple, "zip": zip, "reversed": reversed, "ValueError": ValueError,
}
_SAFE_METHODS = frozenset({"append", "count", "get", "items", "join", "keys", "lower", "replace",
                           "sort", "split", "startswith", "strip", "upper", "values", "apply", "fromkeys", "zfill"})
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

_OPEN_CODE_LICENSES = {"mit", "mit license", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc",
                       "cc0-1.0", "cc-by-4.0"}


def _recursive_texts(value, key=""):
    """Read question/solution and hidden TEST fields from local JSON evaluation files."""
    if isinstance(value, str):
        if value.strip() and any(part in key.casefold() for part in
                                 ("test", "prompt", "question", "instruction", "solution", "answer", "task", "text")):
            yield value
    elif isinstance(value, list):
        for item in value:
            yield from _recursive_texts(item, key)
    elif isinstance(value, dict):
        for name, item in value.items():
            yield from _recursive_texts(item, str(name))


def _read_eval_texts(path: Path) -> list[str]:
    if path.suffix.casefold() in {".json", ".jsonl", ".ndjson"}:
        rows = []
        lines = path.read_text(encoding="utf-8").splitlines() if path.suffix.casefold() != ".json" else [path.read_text(encoding="utf-8")]
        for line_no, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Eval dosyası JSON değil: {path}:{line_no}") from exc
        return [text for row in rows for text in _recursive_texts(row)]
    return [path.read_text(encoding="utf-8", errors="replace")]


def _normalized_digests(text: str) -> set[str]:
    from nyxzos.data.leakage import normalize_for_leakage_tr, normalize_for_leakage_unicode

    return {hashlib.sha256(value.encode("utf-8")).hexdigest()
            for value in {normalize_for_leakage_tr(text), normalize_for_leakage_unicode(text)} if value}


def _rename_solution_names(source: str, seed: int) -> str:
    """Rename local identifiers while preserving function/API names and attribute members."""
    tree = ast.parse(source)
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names.update(node.arg for node in ast.walk(tree) if isinstance(node, ast.arg))
    reserved = names | set(_SAFE_BUILTINS) | set(keyword.kwlist) | {"solve", "self", "ValueError"}
    rng = random.Random(seed)
    replacements = {}
    for name in sorted(names - {"solve", "self"}):
        if name in _SAFE_BUILTINS or keyword.iskeyword(name):
            continue
        candidate = f"v_{rng.randrange(1_000_000):06d}"
        while candidate in reserved:
            candidate = f"v_{rng.randrange(1_000_000):06d}"
        reserved.add(candidate)
        replacements[name] = candidate
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    output, previous = [], None
    for token in tokens:
        if token.type == tokenize.NAME and previous != "." and token.string in replacements:
            token = token._replace(string=replacements[token.string])
        output.append(token)
        if token.type not in {tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                              tokenize.COMMENT, tokenize.ENDMARKER}:
            previous = token.string
    return tokenize.untokenize(output)


def _solution_alias_variant(source: str) -> str | None:
    """Create a distinct equivalent implementation for functions with one final return expression."""
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "solve"]
    returns = [node for node in ast.walk(functions[0])] if functions else []
    return_nodes = [node for node in returns if isinstance(node, ast.Return)]
    fn = functions[0] if functions else None
    if fn is None or len(return_nodes) != 1 or not fn.body or not isinstance(fn.body[-1], ast.Return):
        return None
    target = fn.body[-1]
    expression = ast.get_source_segment(source, target.value) if target.value is not None else "None"
    if not expression:
        return None
    lines = source.splitlines()
    indent = " " * target.col_offset
    lines[target.lineno - 1:target.end_lineno] = [f"{indent}_answer_value = {expression}",
                                                  f"{indent}return _answer_value"]
    changed = "\n".join(lines) + ("\n" if source.endswith("\n") else "")
    return changed if changed != source else None


def augment_training_tasks(tasks: list[dict], *, ident_rename: bool = False, docstring_shuffle: bool = False,
                           multi_solution: bool = False, seed: int = 1234, timeout: float = 2.0
                           ) -> tuple[list[dict], dict]:
    """Add deterministic, train-only identifier/instruction/solution variants; validate new code in pyrun."""
    rng = random.Random(seed)
    generated = []
    report = {"ident_rename": 0, "docstring_shuffle": 0, "multi_solution": 0, "multi_solution_unavailable": 0}
    tr_phrases = ("Python'da şu davranışı sağlayan bir solve fonksiyonu yaz: {text}",
                  "İstenen gereksinimi kodla karşıla: {text}",
                  "solve fonksiyonunun görevi: {text} Uygulamayı yaz.",
                  "Aşağıdaki işi yapan Python çözümü üret: {text}")
    en_phrases = ("Write a Python solve function for this behavior: {text}",
                  "Implement the following requirement in solve: {text}",
                  "Create a solution for this task: {text}",
                  "Provide Python code that satisfies: {text}")
    for index, task in enumerate(tasks):
        language = str(task.get("instruction_language", task.get("language", "tr"))).lower()
        phrases = en_phrases if language.startswith("en") else tr_phrases
        if ident_rename:
            renamed = _rename_solution_names(task["solution"], seed * 1_000_003 + index)
            if renamed != task["solution"]:
                variant = task | {"id": f"{task.get('id', index)}:ident", "solution": renamed,
                                 "augmentation": "ident_rename"}
                ok, reason = verify_task(variant, timeout=timeout)
                if not ok:
                    raise ValueError(f"identifier augmentation pyrun doğrulamasından geçmedi: {reason}")
                generated.append(variant)
                report["ident_rename"] += 1
        if docstring_shuffle:
            phrase = phrases[rng.randrange(len(phrases))]
            generated.append(task | {"id": f"{task.get('id', index)}:instruction", "instruction": phrase.format(
                text=task["instruction"]), "augmentation": "docstring_shuffle"})
            report["docstring_shuffle"] += 1
        if multi_solution:
            alternative = _solution_alias_variant(task["solution"])
            if alternative is None or alternative == task["solution"]:
                report["multi_solution_unavailable"] += 1
            else:
                variant = task | {"id": f"{task.get('id', index)}:solution2", "solution": alternative,
                                 "augmentation": "multi_solution"}
                ok, reason = verify_task(variant, timeout=timeout)
                if not ok:
                    raise ValueError(f"multi-solution pyrun doğrulamasından geçmedi: {reason}")
                generated.append(variant)
                report["multi_solution"] += 1
    report["examples_added"] = len(generated)
    return tasks + generated, report


def load_extra_code_tasks(path: str | Path, *, eval_hash_files=(), eval_files=(), timeout: float = 2.0
                          ) -> tuple[list[dict], dict]:
    """Load explicitly supplied, permissively licensed JSONL tasks and remove local eval/hash matches.

    Required external keys: talimat, çözüm, testler, lisans, kaynak. No network or benchmark download occurs.
    Optional family_id groups related records; otherwise each record gets a distinct external family.
    """
    from nyxzos.data.audit_leakage import _hashes_from_file, audit_leakage

    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Ek kod verisi bulunamadı: {source_path}")
    root = Path(__file__).resolve().parents[3]
    default_hashes = root / "tests/fixtures/eval_v5/hashes.txt"
    hash_paths = [default_hashes, *(Path(item) for item in eval_hash_files)]
    hashes = set().union(*(_hashes_from_file(item) for item in hash_paths))
    eval_paths = [Path(item) for item in eval_files]
    for eval_path in eval_paths:
        if not eval_path.is_file():
            raise FileNotFoundError(f"Ek değerlendirme dosyası yok: {eval_path}")
        for text in _read_eval_texts(eval_path):
            hashes.update(_normalized_digests(text))

    accepted, rejected_leak = [], 0
    for line_no, raw in enumerate(source_path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Ek kod JSONL bozuk: {source_path}:{line_no}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"Ek kod satırı nesne olmalı: {source_path}:{line_no}")
        instruction = item.get("talimat", item.get("instruction"))
        solution = item.get("çözüm", item.get("solution"))
        tests = item.get("testler", item.get("tests"))
        license_name = str(item.get("lisans", item.get("license", ""))).strip()
        origin = str(item.get("kaynak", item.get("source", ""))).strip()
        license_key = re.sub(r"\s+", " ", license_name.casefold())
        if license_key not in _OPEN_CODE_LICENSES:
            raise ValueError(f"Ek kod satırı {line_no}: lisans açık izin listesinde değil ({license_name or 'eksik'})")
        if not all(isinstance(v, str) and v.strip() for v in (instruction, solution, tests, origin)):
            raise ValueError(f"Ek kod satırı {line_no}: talimat/çözüm/testler/lisans/kaynak gerekli")
        task_id = str(item.get("id") or f"{source_path.stem}:{line_no}")
        family = str(item.get("family_id") or task_id)
        task = {"id": f"external:{task_id}", "instruction": instruction, "solution": solution, "tests": tests,
                "family_id": f"external:{family}", "family_split": "train", "split": "train",
                "variant_id": task_id, "variant_holdout": False, "template_holdout": False,
                "value_holdout": False, "instruction_template_id": f"external:{family}",
                "instruction_language": item.get("language", "tr"), "origin": "external_licensed",
                "license": license_name, "source": origin}
        digests = set().union(*(_normalized_digests(text) for text in (instruction, solution, tests)))
        if digests & hashes:
            rejected_leak += 1
            continue
        valid, detail = verify_task(task, timeout=timeout)
        if not valid:
            raise ValueError(f"Ek kod satırı {line_no}: çözüm/test pyrun doğrulamasından geçmedi: {detail}")
        accepted.append(task)

    # Connect the same local artifacts to the repository's audit-leakage report path.
    import tempfile

    with tempfile.TemporaryDirectory(prefix="nyxzos-code-leakage-") as temp:
        eval_hash_path = Path(temp) / "eval_sections.sha256"
        eval_hash_path.write_text("".join(value + "\n" for value in sorted(hashes)), encoding="utf-8")
        artifact = Path(temp) / "extra_code.jsonl"
        artifact.write_text("".join(json.dumps({"question": row["instruction"], "solution": row["solution"],
                                                 "text": row["tests"]}, ensure_ascii=False) + "\n"
                                  for row in accepted), encoding="utf-8")
        audit = audit_leakage([*hash_paths, eval_hash_path],
                              {"synth_math": None, "synth_physics": None, "code_tasks": artifact, "sft_mix": None},
                              eval_files=())
        if not audit["passed"]:
            raise ValueError(f"Ek kod verisi audit-leakage denetiminden geçmedi: {audit['matches']} eşleşme")
        audit = {**audit, "producers": {key: {**value,
                                               "paths": ["<geçici yerel ek-kod dosyası>" for _ in value["paths"]]}
                                      for key, value in audit["producers"].items()}}
    report = {"path": str(source_path), "accepted": len(accepted), "leakage_rejected": rejected_leak,
              "licenses": sorted({row["license"] for row in accepted}), "audit_leakage": audit}
    return accepted, report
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
    renamed = []
    previous_significant = None
    for token in tokens:
        # Attribute names such as `mapping.values()` are API names, not local variables.
        replace_name = token.type == tokenize.NAME and previous_significant != "."
        renamed.append(token._replace(string=replacements.get(token.string, token.string))
                       if replace_name else token)
        if token.type not in {tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                              tokenize.COMMENT, tokenize.ENDMARKER}:
            previous_significant = token.string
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


_COMPOSITE_SPECS = (
    ("combo_filter_count", "Bir listedeki çift sayıların adedini bul.", "Count even numbers in a list.",
     "def solve(values):\n    count = 0\n    for value in values:\n        if value % 2 == 0:\n            count += 1\n    return count"),
    ("combo_dict_sort", "Sözlük anahtarlarını sıralı olarak döndür.", "Return dictionary keys in sorted order.",
     "def solve(data):\n    return sorted(data.keys())"),
    ("combo_split_count", "Metni sözcüklere böl ve sözcük sayısını döndür.", "Split text and return its word count.",
     "def solve(text):\n    return len(text.split())"),
    ("combo_recursive_sum", "Liste toplamını özyinelemeli hesapla.", "Compute a list sum recursively.",
     "def solve(values):\n    if not values:\n        return 0\n    return values[0] + solve(values[1:])"),
    ("combo_filter_sort", "Pozitif sayıları seçip artan sırada döndür.", "Filter positive numbers and sort them ascending.",
     "def solve(values):\n    return sorted(value for value in values if value > 0)"),
)
_COMPOSITE_HELDOUT = frozenset({"combo_split_count", "combo_recursive_sum", "combo_filter_sort"})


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
        ("list_chunk", "Listeyi verilen uzunlukta parçalara ayır.", "Split a list into chunks of the requested size.",
         "def solve(data):\n    values, size = data\n    return [values[i:i + size] for i in range(0, len(values), size)]"),
        ("list_rotate", "Listeyi sağa doğru verilen adım kadar döndür.", "Rotate the list right by the requested number of steps.",
         "def solve(data):\n    values, steps = data\n    if not values:\n        return []\n    steps %= len(values)\n    return values[-steps:] + values[:-steps] if steps else list(values)"),
        ("list_pairwise_diff", "Yan yana gelen sayıların mutlak farklarını döndür.", "Return absolute differences between adjacent numbers.",
         "def solve(values):\n    return [abs(values[i + 1] - values[i]) for i in range(len(values) - 1)]"),
        ("dict_group_parity", "Sayıları çift ve tek anahtarları altında grupla.", "Group numbers under even and odd keys.",
         "def solve(values):\n    result = {'cift': [], 'tek': []}\n    for value in values:\n        result['cift' if value % 2 == 0 else 'tek'].append(value)\n    return result"),
        ("string_collapse_spaces", "Metindeki ardışık boşlukları teke indir.", "Collapse repeated whitespace to single spaces.",
         "def solve(text):\n    return ' '.join(text.split())"),
        ("string_reverse_words", "Sözcük sırasını ters çevirip tek boşlukla birleştir.", "Reverse word order and join with one space.",
         "def solve(text):\n    return ' '.join(list(reversed(text.split())))"),
        ("dp_fibonacci", "n'inci Fibonacci sayısını döngüsel dinamik programlamayla hesapla.", "Compute the nth Fibonacci number iteratively.",
         "def solve(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a"),
        ("dp_stairs", "Bir veya iki basamak çıkışla n basamağa kaç yolla ulaşılacağını bul.", "Count ways to climb n stairs using one or two steps.",
         "def solve(n):\n    if n <= 1:\n        return 1\n    a, b = 1, 1\n    for _ in range(2, n + 1):\n        a, b = b, a + b\n    return b"),
        ("dp_min_coins", "Verilen madeni paralarla hedef tutar için en az para sayısını bul; mümkün değilse -1 döndür.", "Find the fewest coins for a target; return -1 if impossible.",
         "def solve(data):\n    coins, target = data\n    dp = [target + 1] * (target + 1)\n    dp[0] = 0\n    for amount in range(1, target + 1):\n        for coin in coins:\n            if coin <= amount and dp[amount - coin] + 1 < dp[amount]:\n                dp[amount] = dp[amount - coin] + 1\n    return dp[target] if dp[target] <= target else -1"),
        ("date_format_tr", "YYYY-AA-GG tarihini GG.AA.YYYY biçimine çevir.", "Convert a YYYY-MM-DD date to DD.MM.YYYY.",
         "def solve(text):\n    year, month, day = text.split('-')\n    return day + '.' + month + '.' + year"),
        ("date_sort_iso", "ISO biçimindeki tarihleri kronolojik sırada döndür.", "Return ISO-formatted dates in chronological order.",
         "def solve(dates):\n    return sorted(dates)"),
        ("time_format_seconds", "Saniye sayısını SS:DD:SN biçiminde biçimlendir.", "Format seconds as HH:MM:SS.",
         "def solve(total):\n    hours = total // 3600\n    minutes = total % 3600 // 60\n    seconds = total % 60\n    return str(hours).zfill(2) + ':' + str(minutes).zfill(2) + ':' + str(seconds).zfill(2)"),
    ) + _COMPOSITE_SPECS


_PRIMITIVE_LABELS = {
    "liste_dolas": "listeyi dolaş",
    "kosullu_filtre": "koşulu sağlayanları seç",
    "sayac": "eşleşenleri say",
    "sozluk_say": "sözlükteki eşleşmeleri say",
    "siralama": "sonuçları sırala",
    "metin_bol": "metni parçalara böl",
    "ozyineleme": "alt problemi kendine çağır",
    "birikimli_toplam": "ara sonucu biriktir",
    "sonuc_donusumu": "istenen sonucu oluştur",
}


def primitive_skills_from_solution(solution: str) -> list[str]:
    """Extract the small, documented primitive vocabulary from a reference solution AST."""
    try:
        tree = ast.parse(solution)
    except (SyntaxError, TypeError):
        return []
    nodes = list(ast.walk(tree))
    skills: set[str] = set()
    if any(isinstance(node, ast.Return) for node in nodes):
        skills.add("sonuc_donusumu")
    loops = [node for node in nodes if isinstance(node, (ast.For, ast.AsyncFor, ast.While))]
    if loops or any(isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) for node in nodes):
        skills.add("liste_dolas")
    if any(isinstance(node, ast.If) for node in nodes) or any(
            isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp))
            and any(gen.ifs for gen in node.generators) for node in nodes):
        skills.add("kosullu_filtre")
    if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"sorted", "reversed"}
           or isinstance(node, ast.Attribute) and node.attr == "sort" for node in nodes):
        skills.add("siralama")
    if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "split"
           for node in nodes):
        skills.add("metin_bol")
    fn_names = {node.name for node in nodes if isinstance(node, ast.FunctionDef)}
    if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in fn_names
           for node in nodes):
        skills.add("ozyineleme")
    dict_ops = any(isinstance(node, (ast.Dict, ast.DictComp)) for node in nodes) or any(
        isinstance(node, ast.Attribute) and node.attr in {"get", "items", "keys", "values"} for node in nodes)
    if dict_ops:
        skills.add("sozluk_say")
    if any(isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add) for node in nodes):
        skills.add("birikimli_toplam")
    if any(isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add)
           and isinstance(node.value, ast.Constant) and node.value.value == 1 for node in nodes):
        skills.add("sayac")
    if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"sum", "len", "count"}
           for node in nodes):
        skills.add("sayac")
    if "sozluk_say" in skills and any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                                      and node.func.attr == "get" for node in nodes):
        skills.add("sayac")
    return sorted(skills)


def _make_plan(skills: list[str]) -> str:
    actions = [_PRIMITIVE_LABELS[skill] for skill in skills if skill in _PRIMITIVE_LABELS]
    if not actions:
        actions = ["girdiyi incele"]
    # Group actions when a solution uses several primitives, retaining every AST-backed step.
    if len(actions) == 1:
        steps = ["girdiyi incele", actions[0], "sonucu döndür"]
    else:
        steps = [" ve ".join(actions[i:i + 2]) for i in range(0, len(actions), 2)]
        steps.append("sonucu döndür")
    steps = steps[:4]
    return "\n".join(f"{i}) {step}" for i, step in enumerate(steps, 1))


def validate_task_plan(task: dict) -> bool:
    """Validate plan/skill agreement against solution AST only; hidden tests are not consulted."""
    skills = task.get("primitive_skills")
    plan = task.get("plan")
    if not isinstance(skills, list) or not isinstance(plan, str):
        return False
    ast_skills = set(primitive_skills_from_solution(str(task.get("solution", ""))))
    if not set(skills) <= ast_skills:
        return False
    if not 2 <= len(plan.splitlines()) <= 4:
        return False
    return all(_PRIMITIVE_LABELS[skill] in plan for skill in skills if skill in _PRIMITIVE_LABELS)


def _build_task_draft(index: int, seed: int) -> dict[str, object]:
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
    elif family == "list_chunk": cases = [([[1, 2, 3, 4, 5], 2], [[1, 2], [3, 4], [5]]), ([[], 3], []), ([[7], 4], [[7]])]
    elif family == "list_rotate": cases = [([[1, 2, 3, 4], 1], [4, 1, 2, 3]), ([[], 3], []), ([[8], 4], [8])]
    elif family == "list_pairwise_diff": cases = [([2, 8, 5], [6, 3]), ([], []), ([4], [])]
    elif family == "dict_group_parity": cases = [([1, 2, 4, 7], {"cift": [2, 4], "tek": [1, 7]}), ([], {"cift": [], "tek": []}), ([0, -3], {"cift": [0], "tek": [-3]})]
    elif family == "string_collapse_spaces": cases = [("  iki   küçük\t sözcük ", "iki küçük sözcük"), ("", ""), ("tek", "tek")]
    elif family == "string_reverse_words": cases = [("ankara izmir bursa", "bursa izmir ankara"), ("", ""), ("tek", "tek")]
    elif family == "dp_fibonacci":
        n = rng.randint(2, 12); a, b = 0, 1
        for _ in range(n): a, b = b, a + b
        cases = [(n, a), (0, 0), (1, 1)]
    elif family == "dp_stairs":
        n = rng.randint(2, 12); a, b = 1, 1
        for _ in range(2, n + 1): a, b = b, a + b
        cases = [(n, b), (0, 1), (1, 1)]
    elif family == "dp_min_coins": cases = [([[1, 3, 4], 6], 2), ([[2, 4], 7], -1), ([[1], 0], 0)]
    elif family == "date_format_tr": cases = [("2026-12-22", "22.12.2026"), ("2001-01-09", "09.01.2001"), ("1999-10-31", "31.10.1999")]
    elif family == "date_sort_iso": cases = [(["2026-12-22", "2020-01-03", "2024-06-12"], ["2020-01-03", "2024-06-12", "2026-12-22"]), ([], []), (["2000-01-01"], ["2000-01-01"])]
    elif family == "time_format_seconds": cases = [(3661, "01:01:01"), (0, "00:00:00"), (59, "00:00:59")]
    elif family == "combo_filter_count": cases = [([1, 2, 4, 7], 2), ([], 0), ([-2, 3, 8], 2)]
    elif family == "combo_dict_sort": cases = [({"z": 1, "a": 2}, ["a", "z"]), ({}, []), ({"x": 1}, ["x"])]
    elif family == "combo_split_count": cases = [("iki kısa sözcük", 3), ("", 0), ("tek", 1)]
    elif family == "combo_recursive_sum": cases = [([1, 2, 3], 6), ([], 0), ([-2, 5], 3)]
    elif family == "combo_filter_sort": cases = [([4, -1, 2, -3], [2, 4]), ([], []), ([0, -2], [])]
    else:
        raise ValueError(f"test vakası yazılmamış görev ailesi: {family}")
    variant_index = index // len(specs)
    language = "tr" if variant_index % 2 == 0 else "en"
    # Put one heldout template in the first four variants so short recipe smokes
    # still exercise the marked split. Across TR variants this visits all 4 IDs.
    template_index = (0, 3, 1, 2)[(variant_index // 2) % 4]
    if language == "tr":
        instruction_templates = (
            "İstenen işlemi uygula: {task}",
            "solve fonksiyonunda şu kuralı yerine getir: {task}",
            "Verilen girdiye göre beklenen sonucu üret: {task}",
            "Aşağıdaki davranışı sağlayan bir çözüm yaz: {task}",
        )
    else:
        instruction_templates = (
            "Apply the requested operation: {task}",
            "Implement this rule in solve: {task}",
            "Produce the expected result for the input: {task}",
            "Write a solution with this behavior: {task}",
        )
    base_instruction = tr if language == "tr" else en
    instruction = instruction_templates[template_index].format(task=base_instruction)
    explanation = _EXPLANATIONS[language][(variant_index // 2) % len(_EXPLANATIONS[language])]
    instruction = f"{instruction} {explanation}"
    solution = _vary_solution(family, solution, variant_index, language)
    parametric_arg = _mutate_value(cases[0][0], variant_index)
    return {
        "family": family,
        "instruction": instruction,
        "solution": solution,
        "cases": cases,
        "parametric_arg": parametric_arg,
        "variant_index": variant_index,
        "language": language,
        "template_index": template_index,
        "seed": seed,
    }


def _finalize_task_draft(draft: dict[str, object], *, parametric_ok: bool,
                         parametric_expected: object) -> dict[str, str]:
    family = str(draft["family"])
    instruction = str(draft["instruction"])
    solution = str(draft["solution"])
    cases = list(draft["cases"])  # type: ignore[arg-type]
    parametric_arg = draft["parametric_arg"]
    variant_index = int(draft["variant_index"])  # type: ignore[arg-type]
    language = str(draft["language"])
    template_index = int(draft["template_index"])  # type: ignore[arg-type]
    seed = int(draft["seed"])  # type: ignore[arg-type]
    if parametric_ok:
        cases.append((parametric_arg, parametric_expected))
    else:
        cases.append(cases[0])
    tests = _case_tests(cases)
    family_split = _family_split_map(seed)[family]
    template_id = f"{family}:{language}:{template_index}"
    template_holdout = (family_split == "train" and
                        ((language == "tr" and template_index == 3)
                         or (language == "en" and template_index == 0)))
    value_holdout = (family_split == "train" and language == "tr" and template_index == 1
                     and variant_index >= 4)
    value_id = hashlib.sha256(tests.encode("utf-8")).hexdigest()
    in_family_validation = template_holdout
    # Keep `split` family-only (train/dev/test) for existing recipe consumers.
    # The architecture/evaluation path can additionally select unseen variants
    # from the train families through `variant_holdout`.
    primitive_skills = primitive_skills_from_solution(solution)
    composite = family.startswith("combo_")
    return {"instruction": instruction, "solution": solution, "tests": tests,
            "family_id": family, "split": family_split, "family_split": family_split,
            "variant_holdout": in_family_validation,
            "template_holdout": template_holdout, "value_holdout": value_holdout,
            "instruction_template_id": template_id, "instruction_template_family_id": f"{family}:{template_index}",
            "instruction_language": language,
            "variant_split": "in_family_val" if in_family_validation else "train",
            "value_id": value_id,
            "variant_index": str(variant_index), "variant_id": f"{family}:{variant_index}",
            "origin": "programatik", "primitive_skills": primitive_skills,
            "primitive_degree": min(3, max(1, len(primitive_skills))),
            "plan": _make_plan(primitive_skills), "composite": composite,
            "composite_holdout": family in _COMPOSITE_HELDOUT if composite else False,
            "composition_id": "+".join(primitive_skills) if composite else None}


def _make_task(index: int, seed: int) -> dict[str, str]:
    draft = _build_task_draft(index, seed)
    # Each family receives changing hidden input values, including families whose original
    # hand-written examples were fixed. Expected output comes from the trusted template and
    # the resulting complete test block is then executed in pyrun by generate_tasks().
    try:
        parametric_expected = _expected_generated_solution(str(draft["solution"]), draft["parametric_arg"])
        parametric_ok = True
    except (ArithmeticError, IndexError, KeyError, TypeError, ValueError, RecursionError):
        parametric_expected = None
        parametric_ok = False
    return _finalize_task_draft(draft, parametric_ok=parametric_ok, parametric_expected=parametric_expected)


def _make_tasks(indices, seed: int, *, timeout: float = 2.0) -> list[dict[str, str]]:
    """Build many task indices with batched pyrun subprocess evaluation (timeout preserved)."""
    drafts = [_build_task_draft(index, seed) for index in indices]
    if not drafts:
        return []
    batch_items = [
        (str(draft["solution"]), [draft["parametric_arg"]], list(draft["cases"]))  # type: ignore[arg-type]
        for draft in drafts
    ]
    results = _eval_and_verify_batch_in_pyrun(batch_items, timeout=timeout, verify_cases=False)
    tasks: list[dict[str, str]] = []
    for draft, res in zip(drafts, results):
        eval_ok, eval_val = res["eval"][0]
        tasks.append(_finalize_task_draft(draft, parametric_ok=eval_ok, parametric_expected=eval_val))
    return tasks


_PRIMITIVE_TASKS = {
    # Each curriculum family isolates one learning objective. The reference implementation
    # may use ordinary Python syntax around it (for example, a return statement); the label
    # names the taught operation and is checked to be present in the solution AST.
    "liste_dolas": ("def solve(values):\n    return [value * 2 for value in values]",
                    "Bir listedeki her sayıyı iki katına çıkarıp sırayı koruyarak döndür."),
    "kosullu_filtre": ("def solve(values):\n    return [value for value in values if value > 0]",
                       "Listedeki pozitif sayıları sırayı koruyarak seç."),
    "sayac": ("def solve(values):\n    return sum(1 for value in values if value % 2 == 0)",
              "Listedeki çift değerlerin sayısını bul."),
    "sozluk_say": ("def solve(values):\n    result = {}\n    for value in values:\n        result[value] = result.get(value, 0) + 1\n    return result",
                   "Listedeki değerlerin frekans sözlüğünü oluştur."),
    "siralama": ("def solve(values):\n    return sorted(values)",
                 "Sayıları küçükten büyüğe sırala."),
    "metin_bol": ("def solve(data):\n    return data[0].split(data[1])",
                  "Metni verilen ayıraca göre parçalara böl."),
    "ozyineleme": ("def solve(number):\n    if number <= 0:\n        return 0\n    return number + solve(number - 1)",
                   "Birden n'e kadar olan sayıların toplamını özyinelemeyle hesapla."),
    "birikimli_toplam": ("def solve(values):\n    total = 0\n    for value in values:\n        total += value\n    return total",
                         "Listedeki değerleri bir ara toplamda biriktir."),
    "sonuc_donusumu": ("def solve(value):\n    return value * 3 + 1",
                       "Verilen sayıyı üçle çarpıp bir ekleyerek sonucu döndür."),
}


def generate_primitive_tasks(per_primitive: int = 20, seed: int = 21, *, timeout: float = 2.0) -> list[dict]:
    """Build a deterministic, sandbox-verified singleton-primitive curriculum.

    These tasks are an explicit add-on so existing ``generate_tasks(n)`` counts and
    historical recipe behavior remain stable. Families are primitive-specific, while
    parameter variants remain in the same family for family-heldout splitting.
    """
    if per_primitive < 20:
        raise ValueError("her ilkel beceri için en az 20 görev gerekir")
    rng = random.Random(seed)
    tasks = []
    drafts = []
    for skill, (solution, description) in sorted(_PRIMITIVE_TASKS.items()):
        for variant in range(per_primitive):
            values = [rng.randint(-30, 60) for _ in range(6)]
            text_values = ["elma", "kitap", "mavi", "yol", "soru", "kahve"]
            if skill == "liste_dolas":
                arg = values[:4]; expected = [x * 2 for x in arg]
            elif skill == "kosullu_filtre":
                arg = values[:5]; expected = [x for x in arg if x > 0]
            elif skill == "sayac":
                arg = values[:5]; expected = sum(x % 2 == 0 for x in arg)
            elif skill == "sozluk_say":
                arg = [text_values[(variant + i) % len(text_values)] for i in range(variant % 5 + 2)]
                expected = {item: arg.count(item) for item in dict.fromkeys(arg)}
            elif skill == "siralama":
                arg = values[:5]; expected = sorted(arg)
            elif skill == "metin_bol":
                arg = ["|".join(text_values[:variant % 4 + 2]), "|"]
                expected = arg[0].split(arg[1])
            elif skill == "ozyineleme":
                arg = variant % 12; expected = sum(range(arg + 1))
            elif skill == "birikimli_toplam":
                arg = values[:variant % 5 + 1]; expected = sum(arg)
            else:
                arg = values[0]; expected = arg * 3 + 1
            if skill in {"liste_dolas", "kosullu_filtre", "sayac", "siralama", "birikimli_toplam"}:
                alternatives = [values[:2], values[2:5]]
            elif skill == "sozluk_say":
                alternatives = [[text_values[variant % len(text_values)]], []]
            elif skill == "metin_bol":
                alternatives = [["tek|parça", "|"], ["boş ayraç yok", "|"]]
            elif skill == "ozyineleme":
                alternatives = [0, 1 + variant % 5]
            else:
                alternatives = [0, -variant - 1]
            drafts.append((skill, variant, solution, description, arg, expected, alternatives))

    batch_items = [
        (solution, alternatives, [(arg, expected)])
        for _, _, solution, _, arg, expected, alternatives in drafts
    ]
    batch_results = _eval_and_verify_batch_in_pyrun(batch_items, timeout=timeout, verify_cases=True)
    for (skill, variant, solution, description, arg, expected, alternatives), res in zip(drafts, batch_results):
        cases = [(arg, expected)]
        for other, (ok_eval, val_eval) in zip(alternatives, res["eval"]):
            if not ok_eval:
                raise RuntimeError(f"ilkel görev parametrik çözümü başarısız ({skill}/{variant}): {val_eval}")
            cases.append((other, val_eval))
        tests = _case_tests(cases)
        test_issue = _validate_source(tests, solution=False)
        if test_issue or not res["verified"]:
            reason = test_issue or str(res.get("error") or "batch verify failed")
            raise RuntimeError(f"ilkel görev sandbox doğrulaması başarısız ({skill}/{variant}): {reason}")
        language = "tr" if variant % 2 == 0 else "en"
        instruction = (description if language == "tr" else f"Implement this operation: {description}")
        task = {
            "instruction": instruction, "solution": solution, "tests": tests,
            "family_id": f"primitive_{skill}", "split": "train", "family_split": "train",
            "origin": "programatik", "primitive_skills": [skill], "primitive_degree": 1,
            "composition_id": skill, "composite": False, "composite_holdout": False,
            "variant_index": str(variant), "variant_id": f"primitive_{skill}:{variant}",
            "instruction_language": language, "instruction_template_id": f"primitive_{skill}:{language}:{variant % 4}",
            "plan": _make_plan([skill]),
        }
        if not validate_task_plan(task):
            raise RuntimeError(f"ilkel görev planı AST ile uyuşmuyor ({skill}/{variant})")
        tasks.append(task)
    from nyxzos.data.leakage import filter_generated_records
    filtered = filter_generated_records(tasks, lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True))
    if len(filtered) != len(tasks):
        raise ValueError("Sınav sızıntı filtresi ilkel kod görevlerini reddetti")
    return tasks


def _family_split_map(seed: int) -> dict[str, str]:
    """Assign whole task families to a deterministic 80/10/10 train/dev/test split."""
    families = [spec[0] for spec in _family_specs()]
    random.Random(seed).shuffle(families)
    train_end = max(1, int(len(families) * 0.8))
    dev_end = max(train_end + 1, int(len(families) * 0.9)) if len(families) > 2 else train_end
    split = {family: "train" if i < train_end else "dev" if i < dev_end else "test"
             for i, family in enumerate(families)}
    # Reserve distinct, explicit composition-heldout families. Their individual primitives
    # occur in base training tasks and in other composite combinations.
    for family in ("string_word_count", "recursion_sum"):
        if family in split:
            split[family] = "train"
    for family in _COMPOSITE_SPECS:
        split[family[0]] = "dev" if family[0] in _COMPOSITE_HELDOUT else "train"
    return split


def split_tasks_v5(tasks: list[dict], *, include_composite: bool = False):
    """Create value-, instruction-template-, and whole-family held-outs without overlap."""
    composite = [task for task in tasks if task.get("composite_holdout") is True]
    family = [task for task in tasks if task.get("family_split", task.get("split")) in {"dev", "test"}
              and task.get("composite_holdout") is not True]
    in_family = [task for task in tasks if task.get("family_split", task.get("split")) == "train"]
    template = [task for task in in_family if task.get("template_holdout") is True]
    value = [task for task in in_family if task.get("value_holdout") is True
             and task.get("template_holdout") is not True]
    # Very small smoke sets may not reach the generator's normal value_holdout index.
    # Stratify a small fallback by family and template form (shared across TR/EN),
    # retaining at least one training row from every eligible group.
    if not value:
        by_family_template: dict[tuple[str, str], list[dict]] = {}
        for task in in_family:
            if task.get("template_holdout") is True:
                continue
            template_form = task.get("instruction_template_family_id")
            if template_form is None:
                template_id = str(task.get("instruction_template_id", ""))
                pieces = template_id.rsplit(":", 2)
                template_form = f"{pieces[0]}:{pieces[-1]}" if len(pieces) == 3 else template_id
            by_family_template.setdefault((str(task["family_id"]), str(template_form)), []).append(task)
        for rows in by_family_template.values():
            distinct_values = {str(row.get("value_id", row.get("tests", ""))) for row in rows}
            if len(rows) > 1 and len(distinct_values) > 1:
                chosen = sorted(rows, key=lambda row: str(row.get("variant_id", row.get("id", ""))))[-1]
                value.append(chosen | {"value_holdout": True})
    value_keys = {str(task.get("value_id") or hashlib.sha256(str(task.get("tests", "")).encode()).hexdigest())
                  for task in value}
    # Any identical hidden input/assertion belongs wholly to value-heldout.
    train = [task for task in in_family if task.get("template_holdout") is not True
             and task.get("value_holdout") is not True
             and str(task.get("value_id") or hashlib.sha256(str(task.get("tests", "")).encode()).hexdigest())
             not in value_keys]
    template_ids = {task.get("instruction_template_id") for task in template}
    if any(task.get("instruction_template_id") in template_ids for task in train):
        raise RuntimeError("şablon-ayrık heldout eğitim şablonuyla çakışıyor")
    if value_keys & {str(task.get("value_id") or hashlib.sha256(str(task.get("tests", "")).encode()).hexdigest())
                     for task in train}:
        raise RuntimeError("değer-ayrık heldout eğitim girdisiyle çakışıyor")
    names = {
        "deger_ayrik": "aynı aile/şablon, farklı test girdileri",
        "sablon_ayrik": "aynı aile, eğitimde görülmemiş instruction_template_id",
        "aile_ayrik": "family_split dev/test; aile bütünü eğitim dışında",
    }
    if include_composite:
        names["bilesik_ayrik"] = "tekil ilkeller eğitimde; bileşik ilkel birleşimi eğitimde yok"
        return train, value, template, family, composite, names
    return train, value, template, family, names


def _mutate_value(value, variant_index: int):
    delta = variant_index + 1
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value + delta
    if isinstance(value, float):
        return value + float(delta)
    if isinstance(value, str):
        return f"{value}__varyant{variant_index}"
    if isinstance(value, list):
        return [_mutate_value(item, variant_index) for item in value]
    if isinstance(value, tuple):
        return tuple(_mutate_value(item, variant_index) for item in value)
    if isinstance(value, dict):
        return {_mutate_value(key, variant_index): _mutate_value(item, variant_index)
                for key, item in value.items()}
    return value


_PYRUN_BATCH_CHUNK = 256
_PYRUN_BATCH_MARKER = "__NYXZOS_PYRUN_BATCH__:"


def _run_pyrun_batch_chunk(
    chunk: list[tuple[str, list[object], list[tuple[object, object]]]],
    *,
    timeout: float,
    verify_cases: bool,
) -> list[dict[str, object]] | None:
    """Execute a validated chunk of tasks inside a single isolated pyrun subprocess."""
    for source, _, _ in chunk:
        issue = _validate_source(source, solution=True)
        if issue:
            raise ValueError(f"Üretilen çözüm güvenli şablon doğrulamasından geçmedi: {issue}")

    from nyxzos.tools.pyrun import run_python

    payload_repr = repr(chunk)
    driver = (
        f"_ITEMS = {payload_repr}\n"
        f"_VERIFY = {bool(verify_cases)!r}\n"
        "_OUT = []\n"
        "for _src, _eval_args, _base_cases in _ITEMS:\n"
        "    _ns = {}\n"
        "    try:\n"
        "        exec(compile(_src, '<batch-task>', 'exec'), _ns, _ns)\n"
        "        _solve = _ns['solve']\n"
        "    except Exception as _exc:\n"
        "        _OUT.append({'eval': [(False, repr(_exc)) for _ in _eval_args], 'verified': False, 'error': repr(_exc)})\n"
        "        continue\n"
        "    _eval_out = []\n"
        "    for _arg in _eval_args:\n"
        "        try:\n"
        "            _eval_out.append((True, _solve(_arg)))\n"
        "        except (ArithmeticError, IndexError, KeyError, TypeError, ValueError, RecursionError) as _exc:\n"
        "            _eval_out.append((False, repr(_exc)))\n"
        "    _verified = True\n"
        "    _err = ''\n"
        "    if _VERIFY:\n"
        "        try:\n"
        "            for _carg, _cexp in _base_cases:\n"
        "                assert _solve(_carg) == _cexp\n"
        "            for _arg, (_ok, _val) in zip(_eval_args, _eval_out):\n"
        "                if _ok:\n"
        "                    assert _solve(_arg) == _val\n"
        "        except Exception as _exc:\n"
        "            _verified = False\n"
        "            _err = repr(_exc)\n"
        "    _OUT.append({'eval': _eval_out, 'verified': _verified, 'error': _err})\n"
        f"print({_PYRUN_BATCH_MARKER!r} + repr(_OUT))\n"
    )
    batch_timeout = max(float(timeout), min(30.0, float(timeout) * 4.0))
    result = run_python(driver, "", timeout=batch_timeout, max_output=2_000_000)
    if not result["ok"] or result["tests_passed"] is not True:
        return None
    stdout = str(result["stdout"])
    marker_lines = [ln for ln in stdout.splitlines() if ln.startswith(_PYRUN_BATCH_MARKER)]
    if not marker_lines:
        return None
    try:
        parsed = ast.literal_eval(marker_lines[-1][len(_PYRUN_BATCH_MARKER):])
    except (SyntaxError, ValueError, RecursionError):
        return None
    if not isinstance(parsed, list) or len(parsed) != len(chunk):
        return None
    return parsed


def _eval_and_verify_batch_in_pyrun(
    items: list[tuple[str, list[object], list[tuple[object, object]]]],
    *,
    timeout: float = 2.0,
    verify_cases: bool = True,
) -> list[dict[str, object]]:
    """Evaluate and optionally verify items in batched pyrun chunks, falling back per-item on failure/timeout."""
    out: list[dict[str, object]] = []
    for start in range(0, len(items), _PYRUN_BATCH_CHUNK):
        chunk = items[start:start + _PYRUN_BATCH_CHUNK]
        parsed = _run_pyrun_batch_chunk(chunk, timeout=timeout, verify_cases=verify_cases)
        if parsed is not None:
            out.extend(parsed)
            continue
        # Chunk timed out or failed: isolate each item in its own pyrun subprocess with exact caller timeout.
        for source, eval_args, base_cases in chunk:
            eval_out: list[tuple[bool, object]] = []
            for arg in eval_args:
                try:
                    val = _expected_generated_solution(source, arg)
                    eval_out.append((True, val))
                except (ArithmeticError, IndexError, KeyError, TypeError, ValueError, RecursionError, RuntimeError) as exc:
                    eval_out.append((False, str(exc)))
            verified = True
            err = ""
            if verify_cases:
                all_cases = list(base_cases) + [
                    (arg, val) for arg, (ok_ev, val) in zip(eval_args, eval_out) if ok_ev
                ]
                verified, err = verify_task({"solution": source, "tests": _case_tests(all_cases)}, timeout=timeout)
            out.append({"eval": eval_out, "verified": verified, "error": err})
    return out


def _expected_generated_solution(source: str, arg):
    """Evaluate only a generator-owned, allow-list-validated template for a new parametric case."""
    issue = _validate_source(source, solution=True)
    if issue:
        raise ValueError(f"Üretilen çözüm güvenli şablon doğrulamasından geçmedi: {issue}")
    from nyxzos.tools.pyrun import run_python

    result = run_python(source, f"print(repr(solve({arg!r})))")
    if not result["ok"] or result["tests_passed"] is not True:
        if result.get("reddedildi") or result.get("timed_out"):
            raise RuntimeError(f"pyrun çalıştırılamadı: {result['stderr']}")
        raise ValueError(f"Parametrik girdi çözülemedi: {result['stderr']}")
    try:
        return ast.literal_eval(str(result["stdout"]).strip())
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("Geçersiz pyrun sonucu") from exc


def generate_tasks(n: int = 3000, seed: int = 21, *, timeout: float = 2.0) -> list[dict[str, str]]:
    if n < 0:
        raise ValueError("n negatif olamaz")
    tasks: list[dict[str, str]] = []
    specs = _family_specs()
    candidate_order: list[int] | None = None
    # Tiny smoke sets need enough variants per family to populate every evaluation
    # axis. Spread them across representative families instead of taking only the
    # first one or two variants from every family.
    if 3 <= n < len(specs) * 6:
        family_map = _family_split_map(seed)
        composite_indices = [index for index, spec in enumerate(specs) if spec[0].startswith("combo_")]
        core_families = {"string_word_count", "recursion_sum"}
        core_indices = [index for index, spec in enumerate(specs) if spec[0] in core_families]
        family_count = min(len(specs), max(3, n // 6, len(composite_indices) + len(core_indices) + 3))
        selected: list[int] = []
        for split_name in ("train", "dev", "test"):
            selected.append(next(index for index, spec in enumerate(specs)
                                 if family_map[spec[0]] == split_name))
        selected.extend(index for index in composite_indices if index not in selected)
        selected.extend(index for index in core_indices if index not in selected)
        selected.extend(index for index, spec in enumerate(specs)
                        if family_map[spec[0]] == "train" and index not in selected)
        if len(selected) < family_count:
            selected.extend(index for index in range(len(specs)) if index not in selected)
        selected = selected[:family_count]
        per_family, extra = divmod(n, family_count)
        candidate_order = []
        for variant in range(per_family):
            candidate_order.extend(variant * len(specs) + family_index for family_index in selected)
        candidate_order.extend(per_family * len(specs) + family_index for family_index in selected[:extra])
        used = set(candidate_order)
        for variant in range(per_family, per_family + n * 3):
            for family_index in selected:
                fallback = variant * len(specs) + family_index
                if fallback not in used:
                    candidate_order.append(fallback)
                    used.add(fallback)
    candidate = 0
    max_candidates = len(candidate_order) if candidate_order is not None else max(n * 3, n)
    while len(tasks) < n and candidate < max_candidates:
        remaining = n - len(tasks)
        chunk_len = min(remaining, _PYRUN_BATCH_CHUNK, max_candidates - candidate)
        chunk_indices = [
            candidate_order[candidate + offset] if candidate_order is not None else (candidate + offset)
            for offset in range(chunk_len)
        ]
        candidate += chunk_len
        drafts = [_build_task_draft(task_index, seed) for task_index in chunk_indices]
        batch_items = [
            (str(draft["solution"]), [draft["parametric_arg"]], list(draft["cases"]))  # type: ignore[arg-type]
            for draft in drafts
        ]
        results = _eval_and_verify_batch_in_pyrun(batch_items, timeout=timeout, verify_cases=True)
        for draft, res in zip(drafts, results):
            if len(tasks) >= n:
                break
            eval_ok, eval_val = res["eval"][0]
            task = _finalize_task_draft(draft, parametric_ok=eval_ok, parametric_expected=eval_val)
            test_issue = _validate_source(task["tests"], solution=False)
            if res["verified"] and test_issue is None:
                tasks.append(task)
    if len(tasks) != n:
        raise RuntimeError(f"{n} doğrulanmış görev üretilemedi; yalnız {len(tasks)} görev geçti")
    from nyxzos.data.leakage import filter_generated_records
    filtered = filter_generated_records(tasks, lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True))
    if len(filtered) != len(tasks):
        raise ValueError(f"Sınav sızıntı filtresi {len(tasks) - len(filtered)} kod görevini reddetti; eğitim durduruldu")
    return filtered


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
