import json, sys
sys.path.insert(0, ".")
from src.rag.retrieve import detect_year_intent

with open("data/eval/predictions_int4_nf4.jsonl", encoding="utf-8") as f:
    entries = [json.loads(l) for l in f if l.strip()]

n = len(entries)
fields = ["keyword_recall", "citation_present", "source_file_match",
          "correctness", "faithfulness", "completeness", "relevance",
          "citation_accuracy", "hallucination_detected"]

print("=== INT4 NF4 Results (n=%d) ===" % n)
for field in fields:
    vals = [e[field] for e in entries if field in e]
    if not vals:
        print("  %-25s  (no data)" % field)
        continue
    if isinstance(vals[0], bool):
        pct = 100 * sum(vals) / len(vals)
        print("  %-25s  %.1f%%" % (field, pct))
    else:
        avg = sum(vals) / len(vals)
        print("  %-25s  %.3f" % (field, avg))

print()
year_grouped = sum(1 for e in entries if e.get("retrieved_context", "").startswith("=== Year"))
flat = sum(1 for e in entries if e.get("retrieved_context", "").startswith("[Source:"))
sources_in_ans = sum(1 for e in entries if "Sources:" in e.get("answer", ""))
print("Context year-grouped: %d/30  flat: %d/30" % (year_grouped, flat))
print("'Sources:' appended:  %d/30" % sources_in_ans)

# Hallucination breakdown by intent
print()
spec_hall = []
gen_hall = []
for e in entries:
    intent = detect_year_intent(e["question"])
    h = e.get("hallucination_detected", False)
    if intent.mode in ("specific", "latest"):
        spec_hall.append(h)
    else:
        gen_hall.append(h)

if spec_hall:
    print("Specific/latest (%d q): hallucination %.1f%%" % (len(spec_hall), 100*sum(spec_hall)/len(spec_hall)))
if gen_hall:
    print("General/when    (%d q): hallucination %.1f%%" % (len(gen_hall), 100*sum(gen_hall)/len(gen_hall)))

# Avg latency
lats = [e["latency_seconds"] for e in entries if "latency_seconds" in e]
if lats:
    print("\nAvg latency: %.1fs  Max: %.1fs" % (sum(lats)/len(lats), max(lats)))
