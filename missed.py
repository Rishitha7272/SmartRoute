import json
import semcache as s

rows = [json.loads(l) for l in open("files/eval_final.jsonl") if l.strip()]
byid = {r["id"]: r for r in rows}


def text_of(r):
    ch = r.get("choices")
    return r["question"] + ("\n" + str(ch) if ch else "")


for pid in ("mmlu_3504_para", "gsm8k_1010_para"):
    r = byid[pid]
    a, b = text_of(byid[r["duplicate_of"]]), text_of(r)
    print(pid)
    print("  similarity    :", round(float(s.embed(a) @ s.embed(b)), 3))
    print("  numbers equal :", s.numbers(a) == s.numbers(b))
    print("  names equal   :", s.caps(a) == s.caps(b),
          "| only in original:", s.caps(a) - s.caps(b), "| only in paraphrase:", s.caps(b) - s.caps(a))
    print("  cross-encoder :", round(s.verify_score(b, a), 3), "(new, cached order)",
          round(s.verify_score(a, b), 3), "(cached, new order)")
    print("  original  :", a[:160].replace("\n", " "))
    print("  paraphrase:", b[:160].replace("\n", " "))