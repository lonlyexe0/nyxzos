import re
from pathlib import Path

from nyxzos.world import protocol


ROOT = Path(__file__).resolve().parents[2]
CSHARP = ROOT / "unity" / "NyxzosBridge" / "ProtocolV1.cs"


def _fields(class_name):
    source = CSHARP.read_text(encoding="utf-8")
    match = re.search(r"\bclass\s+" + re.escape(class_name) + r"\b[^\{]*\{([^}]*)\}", source, re.S)
    assert match, f"C# protocol class {class_name} missing"
    return {name.removeprefix("@"): typ for typ, name in re.findall(
        r"\bpublic\s+([\w\[\]]+)\s+(@?\w+)\s*;", match.group(1))}


def test_csharp_protocol_v1_fields_match_python_schema():
    room_source = (ROOT / "unity" / "NyxzosBridge" / "RoomSceneBuilder.cs").read_text(encoding="utf-8")
    assert 'schema_version = "nyx-world/1"' in room_source
    message_classes = {
        "reset": "ResetMessage",
        "observation": "ObservationMessage",
        "action": "ActionMessage",
        "reward": "RewardMessage",
        "episode": "EpisodeMessage",
    }
    common = set(protocol._COMMON)
    for kind, class_name in message_classes.items():
        actual = set(_fields(class_name))
        spec = protocol._FIELDS[kind]
        required = common | {name for name, (is_required, _validator) in spec.items() if is_required}
        allowed = common | set(spec)
        assert required <= actual, f"{class_name} misses {sorted(required - actual)}"
        assert actual <= allowed, f"{class_name} has unsupported fields {sorted(actual - allowed)}"

    object_fields = set(_fields("WireObject"))
    assert object_fields == set(protocol._OBJECT)
    assert set(_fields("WireScene")) == {"room", "gravity", "objects"}
    assert set(_fields("WireRoom")) == {"size"}
    assert set(_fields("CameraMessage")) == set(protocol._CAMERA)
    assert set(_fields("EpisodeStep")) == {"observation", "action", "reward"}


def test_tcp_client_is_newline_delimited_and_utf8():
    source = (ROOT / "unity" / "NyxzosBridge" / "TcpJsonLineClient.cs").read_text(encoding="utf-8")
    assert 'NewLine = "\\n"' in source
    assert "UTF8Encoding(false)" in source
    assert "ReadLine()" in source
