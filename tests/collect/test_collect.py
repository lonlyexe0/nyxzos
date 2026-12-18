import io
import json

from nyxzos.collect.__main__ import collect_one, main, report
from nyxzos.data.sft import validate_conversation


def test_missing_consent_writes_nothing(tmp_path):
    output=tmp_path/"chats.jsonl"
    stdin=io.StringIO("yazar\nHAYIR\n")
    assert collect_one(output,stdin=stdin,stdout=io.StringIO()) is False
    assert not output.exists()


def test_collect_masks_pii_and_writes_sft_conversation(tmp_path):
    output=tmp_path/"nested"/"chats.jsonl"
    stdin=io.StringIO("Ada\nEVET\nmatematik\nE-posta a@example.com\nİlk yanıt\nGüzel soru\nİkinci yanıt\n/bitir\n")
    assert collect_one(output,stdin=stdin,stdout=io.StringIO()) is True
    record=json.loads(output.read_text())
    assert record["messages"][0]["content"]=="E-posta <EMAIL>"
    assert record["meta"]["origin"]=="human" and record["meta"]["consent"] is True
    assert record["meta"]["license"]=="CC BY 4.0"
    validate_conversation(record["messages"])


def test_module_default_action_is_collection(tmp_path):
    output=tmp_path/"default.jsonl"
    stdin=io.StringIO("Ada\nEVET\ndil\nSoru 1\nYanıt 1\nSoru 2\nYanıt 2\n/bitir\n")
    assert main(["--out", str(output)], stdin=stdin, stdout=io.StringIO()) == 0
    assert len(output.read_text().splitlines()) == 1


def test_report_counts_five_user_turns_and_topics(tmp_path):
    output=tmp_path/"data.jsonl"
    messages=[]
    for _ in range(5):
        messages.extend([{"role":"user","content":"soru"},{"role":"assistant","content":"yanıt"}])
    output.write_text(json.dumps({"messages":messages,"meta":{"topic":"dil"}})+"\n"+
                      json.dumps({"messages":[{"role":"user","content":"s"},{"role":"assistant","content":"a"}],
                                  "meta":{"topic":"mat"}})+"\n")
    result=report(output)
    assert result["conversations"]==2 and result["long_conversations"]==1
    assert result["topics"]=={"dil":1,"mat":1}
    assert result["remaining_conversations"]==4998 and result["remaining_long"]==1249
    assert result["C"] == 2 and result["U"] == 1
    assert result["C_gap"] == 4998 and result["U_gap"] == 1249
