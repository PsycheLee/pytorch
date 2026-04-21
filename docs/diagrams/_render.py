"""Local excalidraw render using v135 pinned bundle (esm.sh latest chain is 404)."""
import json, sys, argparse
from pathlib import Path
from playwright.sync_api import sync_playwright


def bbox(els):
    mx = my = float("inf"); Mx = My = float("-inf")
    for el in els:
        if el.get("isDeleted"): continue
        x, y = el.get("x", 0), el.get("y", 0)
        w, h = el.get("width", 0), el.get("height", 0)
        if el.get("type") in ("arrow", "line") and "points" in el:
            for px, py in el["points"]:
                mx = min(mx, x + px); my = min(my, y + py)
                Mx = max(Mx, x + px); My = max(My, y + py)
        else:
            mx = min(mx, x); my = min(my, y)
            Mx = max(Mx, x + abs(w)); My = max(My, y + abs(h))
    if mx == float("inf"): return (0, 0, 800, 600)
    return (mx, my, Mx, My)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--proxy", default="http://127.0.0.1:8890")
    args = ap.parse_args()

    data = json.loads(args.input.read_text())
    els = [e for e in data["elements"] if not e.get("isDeleted")]
    mx, my, Mx, My = bbox(els)
    pad = 80
    vw = min(int(Mx - mx + pad * 2), 2400)
    vh = max(int(My - my + pad * 2), 600)

    tpl = Path(__file__).parent / "_render_template.html"
    out = args.input.with_suffix(".png")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, proxy={"server": args.proxy})
        page = browser.new_page(viewport={"width": vw, "height": vh}, device_scale_factor=2)
        page.on("pageerror", lambda e: print("[err]", e, file=sys.stderr))
        page.on("requestfailed", lambda r: print("[reqfail]", r.url, file=sys.stderr))
        page.goto(tpl.absolute().as_uri())
        page.wait_for_function("window.__moduleReady === true", timeout=60000)
        r = page.evaluate(f"window.renderDiagram({json.dumps(data)})")
        if not r or not r.get("success"):
            print("[render fail]", r, file=sys.stderr); sys.exit(1)
        page.wait_for_function("window.__renderComplete === true", timeout=30000)
        svg = page.query_selector("#root svg")
        svg.screenshot(path=str(out))
        browser.close()
    print(str(out))


if __name__ == "__main__":
    main()
