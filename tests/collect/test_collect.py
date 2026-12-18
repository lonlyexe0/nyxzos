import io
import json

from nyxzos.collect.__main__ import collect_one, main, report, review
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
    output.write_text(json.dumps({"messages":messages,"meta":{"topic":"dil","review":{"status":"approved"}}})+"\n"+
                      json.dumps({"messages":[{"role":"user","content":"s"},{"role":"assistant","content":"a"}],
                                  "meta":{"topic":"mat","review":{"status":"approved"}}})+"\n")
    result=report(output)
    assert result["conversations"]==2 and result["long_conversations"]==1
    assert result["topics"]=={"dil":1,"mat":1}
    assert result["remaining_conversations"]==4998 and result["remaining_long"]==1249
    assert result["C"] == 2 and result["U"] == 1
    assert result["C_gap"] == 4998 and result["U_gap"] == 1249


def _row(author, messages=None):
    return {"messages": messages or [{"role":"user","content":"Soru"},
                                     {"role":"assistant","content":"Yanıt"}],
            "meta":{"author_alias":author,"topic":"dil","origin":"human"}}


def test_editor_approval_and_rejection_flow(tmp_path):
    source, approved = tmp_path/"in.jsonl", tmp_path/"approved.jsonl"
    source.write_text(json.dumps(_row("Ada"))+"\n"+json.dumps(_row("Bora"))+"\n")
    stdin=io.StringIO("Editör\no\nr\nEksik kaynak\n")
    assert review(source, approved, stdin=stdin, stdout=io.StringIO()) == 0
    rows=[json.loads(line) for line in approved.read_text().splitlines()]
    assert len(rows)==1
    assert rows[0]["meta"]["review"]["editor_alias"]=="Editör"
    assert rows[0]["meta"]["review"]["status"]=="approved"
    assert "date" in rows[0]["meta"]["review"]


def test_same_author_and_editor_cannot_approve(tmp_path):
    source, approved = tmp_path/"in.jsonl", tmp_path/"approved.jsonl"
    source.write_text(json.dumps(_row("Ada"))+"\n")
    output=io.StringIO()
    review(source, approved, stdin=io.StringIO("Ada\n"), stdout=output)
    assert not approved.exists()
    assert "aynı kişi olamaz" in output.getvalue()


def test_dedup_family_is_marked_and_counted_once(tmp_path):
    source, approved = tmp_path/"in.jsonl", tmp_path/"approved.jsonl"
    record=_row("Ada")
    source.write_text(json.dumps(record)+"\n"+json.dumps(record)+"\n")
    review(source, approved, stdin=io.StringIO("Editör\no\no\n"), stdout=io.StringIO())
    rows=[json.loads(line) for line in approved.read_text().splitlines()]
    assert len(rows)==2
    assert rows[0]["meta"]["review"]["duplicate"] is False
    assert rows[1]["meta"]["review"]["duplicate"] is True
    counts=report(approved)
    assert counts["C"]==1 and counts["U"]==0


def test_report_counts_approved_conversations_and_long_target(tmp_path):
    output=tmp_path/"approved.jsonl"
    long_messages=[]
    for _ in range(5):
        long_messages.extend([{"role":"user","content":f"Soru {_}"},
                              {"role":"assistant","content":f"Yanıt {_}"}])
    output.write_text(json.dumps(_row("Ada",long_messages) | {"meta":{"topic":"mat","review":{"status":"approved","family_id":"f1"}}})+"\n"+
                      json.dumps(_row("Bora") | {"meta":{"topic":"dil","review":{"status":"rejected","family_id":"f2"}}})+"\n")
    counts=report(output,target_conversations=2,target_long=1)
    assert counts["C"]==1 and counts["U"]==1
    assert counts["C_gap"]==1 and counts["U_gap"]==0
