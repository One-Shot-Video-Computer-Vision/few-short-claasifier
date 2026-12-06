import json, sys, collections
c = json.load(open(sys.argv[1], encoding="utf-8"))
cats = {x["id"]: x["name"] for x in c["categories"]}
imgs = {i["id"]: i for i in c["images"]}
print("ann keys:", sorted(c["annotations"][0].keys()))
has_bbox = sum(1 for a in c["annotations"] if "bbox" in a)
print(f"annotations={len(c['annotations'])} with_bbox={has_bbox}")
# labels per image
per_img = collections.defaultdict(set)
for a in c["annotations"]:
    per_img[a["image_id"]].add(a["category_id"])
multi = sum(1 for v in per_img.values() if len(v) > 1)
print(f"images_with_ann={len(per_img)} multi_label={multi}")
def _night(ts):
    try: h = int(str(ts)[11:13])
    except (ValueError, TypeError): return False
    return h >= 18 or h < 6

KEEP = {"coyote","deer","rabbit","opossum","raccoon","bobcat","dog","squirrel","cat","skunk","fox"}
rows=[]
for name in KEEP:
    cid = [k for k,v in cats.items() if v==name][0]
    ids = [i for i,v in per_img.items() if v=={cid}]
    seqs = {imgs[i]["seq_id"] for i in ids if i in imgs}
    locs = {imgs[i]["location"] for i in ids if i in imgs}
    night = sum(1 for i in ids if i in imgs and _night(imgs[i].get("date_captured")))
    rows.append((name,len(ids),len(seqs),len(locs), 100*night/max(1,len(ids))))
rows.sort(key=lambda r:-r[2])
print(f"\n{'class':10s}{'images':>8s}{'seqs':>7s}{'cams':>6s}{'night%':>8s}")
for r in rows: print(f"{r[0]:10s}{r[1]:8d}{r[2]:7d}{r[3]:6d}{r[4]:8.0f}")
