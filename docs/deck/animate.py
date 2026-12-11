"""Add slide transitions and auto-playing animations to a pptxgenjs deck.

Usage: python3 animate.py deck.pptx anims.json

anims.json: {"anims": {slide_no: [{name, fx, delay, dur, repeat?}]}, "transitions": {slide_no: name}}
Every effect runs "with previous" at an absolute delay (ms) from the moment the slide opens,
so the slide plays by itself; shapes are found by their objectName (<p:cNvPr name=...>).
"""
import json
import re
import shutil
import sys
import tempfile
import zipfile


class Ids:
    def __init__(self):
        self.n = 4

    def __call__(self):
        self.n += 1
        return self.n


def set_visible(ids, spid):
    return (f'<p:set><p:cBhvr><p:cTn id="{ids()}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
            f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst>'
            f'</p:cBhvr><p:to><p:strVal val="visible"/></p:to></p:set>')


def anim_prop(ids, spid, attr, frm, to, dur):
    def val(v):
        return f'<p:strVal val="{v}"/>'
    return (f'<p:anim calcmode="lin" valueType="num"><p:cBhvr additive="base"><p:cTn id="{ids()}" dur="{dur}" fill="hold"/>'
            f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>{attr}</p:attrName></p:attrNameLst></p:cBhvr>'
            f'<p:tavLst><p:tav tm="0"><p:val>{val(frm)}</p:val></p:tav><p:tav tm="100000"><p:val>{val(to)}</p:val></p:tav></p:tavLst></p:anim>')


def anim_effect(ids, spid, flt, dur):
    return (f'<p:animEffect transition="in" filter="{flt}"><p:cBhvr><p:cTn id="{ids()}" dur="{dur}"/>'
            f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:animEffect>')


def effect(ids, spid, e):
    fx, dur, delay = e["fx"], int(e.get("dur", 500)), int(e.get("delay", 0))
    rep = e.get("repeat")
    cls, preset, sub = "entr", 10, 0
    if fx == "fade":
        body = set_visible(ids, spid) + anim_effect(ids, spid, "fade", dur)
    elif fx == "zoom":
        preset, sub = 53, 16
        body = (set_visible(ids, spid) + anim_prop(ids, spid, "ppt_w", "0", "#ppt_w", dur)
                + anim_prop(ids, spid, "ppt_h", "0", "#ppt_h", dur) + anim_effect(ids, spid, "fade", dur))
    elif fx == "floatUp":
        preset, sub = 42, 0
        body = (set_visible(ids, spid) + anim_effect(ids, spid, "fade", dur)
                + anim_prop(ids, spid, "ppt_x", "#ppt_x", "#ppt_x", dur)
                + anim_prop(ids, spid, "ppt_y", "#ppt_y+.1", "#ppt_y", dur))
    elif fx in ("flyLeft", "flyRight"):
        preset, sub = 2, (8 if fx == "flyLeft" else 2)
        start = "0-#ppt_w/2" if fx == "flyLeft" else "1+#ppt_w/2"
        body = (set_visible(ids, spid) + anim_prop(ids, spid, "ppt_x", start, "#ppt_x", dur)
                + anim_prop(ids, spid, "ppt_y", "#ppt_y", "#ppt_y", dur))
    elif fx == "wipe":
        preset, sub = 22, 8
        body = set_visible(ids, spid) + anim_effect(ids, spid, "wipe(left)", dur)
    elif fx == "wipeUp":
        preset, sub = 22, 4
        body = set_visible(ids, spid) + anim_effect(ids, spid, "wipe(down)", dur)
    elif fx == "spinIn":
        preset, sub = 31, 0  # "Spinner"-like: grow, turn and fade in
        body = (set_visible(ids, spid) + anim_prop(ids, spid, "ppt_w", "0", "#ppt_w", dur)
                + anim_prop(ids, spid, "ppt_h", "0", "#ppt_h", dur)
                + f'<p:anim calcmode="lin" valueType="num"><p:cBhvr><p:cTn id="{ids()}" dur="{dur}" fill="hold"/><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl>'
                  f'<p:attrNameLst><p:attrName>style.rotation</p:attrName></p:attrNameLst></p:cBhvr><p:tavLst><p:tav tm="0"><p:val><p:fltVal val="-360"/></p:val></p:tav>'
                  f'<p:tav tm="100000"><p:val><p:fltVal val="0"/></p:val></p:tav></p:tavLst></p:anim>'
                + anim_effect(ids, spid, "fade", dur))
    elif fx == "pulse":
        cls, preset, sub = "emph", 6, 0
        r = f' repeatCount="{int(rep) * 1000}"' if rep else ""
        body = (f'<p:animScale><p:cBhvr><p:cTn id="{ids()}" dur="{dur}" autoRev="1" fill="hold"{r}/><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr>'
                f'<p:by x="112000" y="112000"/></p:animScale>')
    elif fx == "spin":
        cls, preset, sub = "emph", 8, 0
        body = (f'<p:animRot by="21600000"><p:cBhvr><p:cTn id="{ids()}" dur="{dur}" fill="hold"/><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl>'
                f'<p:attrNameLst><p:attrName>r</p:attrName></p:attrNameLst></p:cBhvr></p:animRot>')
    elif fx == "bob":
        cls, preset, sub = "path", 0, 0
        r = f' repeatCount="{int(rep) * 1000}"' if rep else ""
        body = (f'<p:animMotion origin="layout" path="M 0 0 L 0 -0.025 E" pathEditMode="relative" ptsTypes="">'
                f'<p:cBhvr><p:cTn id="{ids()}" dur="{dur}" autoRev="1" fill="hold"{r}/><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl>'
                f'<p:attrNameLst><p:attrName>ppt_x</p:attrName><p:attrName>ppt_y</p:attrName></p:attrNameLst></p:cBhvr></p:animMotion>')
    else:
        raise ValueError(f"unknown effect {fx}")
    outer = ids()
    return (f'<p:par><p:cTn id="{outer}" presetID="{preset}" presetClass="{cls}" presetSubtype="{sub}" fill="hold" nodeType="withEffect">'
            f'<p:stCondLst><p:cond delay="{delay}"/></p:stCondLst><p:childTnLst>{body}</p:childTnLst></p:cTn></p:par>')


TRANSITIONS = {
    "fade": '<p:fade/>',
    "push": '<p:push dir="u"/>',
    "wipe": '<p:wipe dir="r"/>',
    "split": '<p:split orient="vert" dir="out"/>',
    "zoom": '<p:zoom/>',
}


def timing(effects_xml):
    return ('<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
            '<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
            '<p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>'
            '<p:par><p:cTn id="4" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
            + effects_xml +
            '</p:childTnLst></p:cTn></p:par>'
            '</p:childTnLst></p:cTn></p:par>'
            '</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
            '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
            '</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>')


def main(deck, spec_path):
    spec = json.load(open(spec_path))
    tmp = tempfile.mkdtemp()
    with zipfile.ZipFile(deck) as z:
        z.extractall(tmp)
        names = z.namelist()
    missing = []
    for num, effs in spec["anims"].items():
        p = f"{tmp}/ppt/slides/slide{num}.xml"
        xml = open(p, encoding="utf-8").read()
        ids_by_name = {m.group(2): m.group(1) for m in re.finditer(r'<p:cNvPr id="(\d+)" name="([^"]+)"', xml)}
        ids = Ids()
        parts = []
        for e in effs:
            spid = ids_by_name.get(e["name"])
            if spid is None:
                missing.append((num, e["name"]))
                continue
            parts.append(effect(ids, spid, e))
        trans = spec["transitions"].get(num)
        extra = ""
        if trans:
            extra += f'<p:transition spd="med">{TRANSITIONS[trans]}</p:transition>'
        if parts:
            extra += timing("".join(parts))
        xml = re.sub(r"<p:transition.*?</p:transition>|<p:timing>.*?</p:timing>", "", xml, flags=re.S)
        if "</p:clrMapOvr>" in xml:
            xml = xml.replace("</p:clrMapOvr>", "</p:clrMapOvr>" + extra, 1)
        else:
            xml = xml.replace("</p:cSld>", "</p:cSld>" + extra, 1)
        open(p, "w", encoding="utf-8").write(xml)
    out = deck + ".tmp"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:  # keep the original order ([Content_Types].xml first)
            z.write(f"{tmp}/{n}", n)
    shutil.move(out, deck)
    shutil.rmtree(tmp)
    total = sum(len(v) for v in spec["anims"].values())
    print(f"animated {total - len(missing)} objects on {len(spec['anims'])} slides; missing: {missing}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
