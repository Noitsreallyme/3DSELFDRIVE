"""Dependency-free .glb checker for sdviz assets (python3 check_glb.py models/*.glb)."""
import json, struct, sys

COMP = {5126: ("f", 4), 5123: ("H", 2), 5125: ("I", 4), 5121: ("B", 1)}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

def load(path):
    b = open(path, "rb").read()
    magic, ver, length = struct.unpack_from("<4sII", b, 0)
    assert magic == b"glTF" and ver == 2, "not glTF 2 binary"
    off, js, binc = 12, None, None
    while off < length:
        clen, ctype = struct.unpack_from("<I4s", b, off)
        data = b[off + 8: off + 8 + clen]
        if ctype == b"JSON": js = json.loads(data)
        elif ctype == b"BIN\x00": binc = data
        off += 8 + clen
    return js, binc

def accessor(js, binc, i):
    a = js["accessors"][i]; bv = js["bufferViews"][a["bufferView"]]
    fmt, sz = COMP[a["componentType"]]; n = NCOMP[a["type"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride", sz * n)
    return [struct.unpack_from("<" + fmt * n, binc, start + k * stride) for k in range(a["count"])]

def check(path):
    js, binc = load(path)
    problems = []
    if js.get("images") or js.get("textures"): problems.append("has textures")
    mats = js.get("materials", [])
    for m in mats:
        if "extensions" in m and set(m["extensions"]) - {"KHR_materials_emissive_strength"}:
            problems.append("material ext " + m["name"] + str(list(m["extensions"])))
    # world-space bounds per material (only translation in our files; rotation/scale applied)
    nodes = js["nodes"]
    for n in nodes:
        if "rotation" in n or "scale" in n: problems.append("unapplied rot/scale on " + n["name"])
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []): parent[c] = i
    def world_t(i):
        t = [0, 0, 0]
        while i is not None:
            tr = nodes[i].get("translation", [0, 0, 0]); t = [t[k] + tr[k] for k in range(3)]
            i = parent.get(i)
        return t
    lo, hi, matz = [1e9] * 3, [-1e9] * 3, {}
    tris = 0
    for i, n in enumerate(nodes):
        if "mesh" not in n: continue
        wt = world_t(i)
        for p in js["meshes"][n["mesh"]]["primitives"]:
            pos = accessor(js, binc, p["attributes"]["POSITION"])
            tris += js["accessors"][p["indices"]]["count"] // 3
            mname = mats[p["material"]]["name"] if "material" in p else "-"
            zs = []
            for v in pos:
                w = [v[k] + wt[k] for k in range(3)]
                for k in range(3): lo[k] = min(lo[k], w[k]); hi[k] = max(hi[k], w[k])
                zs.append(w[2])
            matz.setdefault(mname, []).extend(zs)
    roots = js["scenes"][0]["nodes"]
    info = {
        "roots": [nodes[r]["name"] for r in roots],
        "nodes": len(nodes), "materials": [m["name"] for m in mats], "tris": tris,
        "min": [round(x, 3) for x in lo], "max": [round(x, 3) for x in hi],
    }
    if "HeadLight" in matz and "TailLight" in matz:
        hz, tz = sum(matz["HeadLight"]) / len(matz["HeadLight"]), sum(matz["TailLight"]) / len(matz["TailLight"])
        info["front_is_+Z"] = hz > tz
        if not hz > tz: problems.append("vehicle front not +Z")
    if abs(lo[1]) > 0.02 and info["roots"][0] != "TrafficLightHead": problems.append("not on ground: minY=%.3f" % lo[1])
    lamps = {m["name"]: m.get("emissiveFactor") for m in mats if m["name"].startswith("Lamp_")}
    if lamps: info["lamp_emissive"] = lamps
    return info, problems

if __name__ == "__main__":
    bad = 0
    for p in sys.argv[1:]:
        info, probs = check(p)
        print(p.split("/")[-1], json.dumps(info))
        for x in probs: print("   PROBLEM:", x); bad += 1
    sys.exit(1 if bad else 0)
