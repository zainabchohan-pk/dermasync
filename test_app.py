"""Automated checks for the diagnosis logic and the Streamlit web app.

Run:  .venv\\Scripts\\python.exe test_app.py

Part A tests diagnosis.py directly (no browser):
  - a typical input for each of the 6 conditions gets the right diagnosis
  - spot safety rule and the real-photo model
  - explanations, factors and advice are filled in
  - safety flags: steroid conflict, steroid predicted without cream
  - the photo-quality-aware certainty rating
Part B runs app.py headless with Streamlit's AppTest:
  - landing page loads; Start button opens step 1
  - every sample photo gets the right photo check in every lighting mode
  - full flow photo -> questions -> result; answers change the result
  - settings survive moving between steps; manual demo mode; no-face photo is rejected
"""
import re
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

import diagnosis as dx

ROOT = Path(__file__).parent
results = []


def check(desc, cond, detail=""):
    results.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {desc} {detail}")


def part_a():
    print("Part A - diagnosis logic")
    bundle = dx.load_model()
    prototypes = {
        dx.HEALTHY: ({"forehead_redness": 25, "cheek_redness": 26, "jawline_redness": 24,
                      "undereye_darkness": 28, "skin_roughness": 28, "spot_score": 10},
                     {"sleep_hours": 8, "water_glasses": 9, "stress_level": 3,
                      "water_source": 0, "smog_exposure": 0, "uses_formula_cream": 0}),
        dx.HORMONAL: ({"forehead_redness": 40, "cheek_redness": 42, "jawline_redness": 82,
                       "undereye_darkness": 45, "skin_roughness": 62, "spot_score": 65},
                      {"sleep_hours": 6, "water_glasses": 6, "stress_level": 9,
                       "water_source": 0, "smog_exposure": 1, "uses_formula_cream": 0}),
        dx.BARRIER: ({"forehead_redness": 60, "cheek_redness": 75, "jawline_redness": 45,
                      "undereye_darkness": 40, "skin_roughness": 78, "spot_score": 22},
                     {"sleep_hours": 7, "water_glasses": 6, "stress_level": 5,
                      "water_source": 1, "smog_exposure": 1, "uses_formula_cream": 0}),
        dx.STEROID: ({"forehead_redness": 75, "cheek_redness": 85, "jawline_redness": 65,
                      "undereye_darkness": 50, "skin_roughness": 55, "spot_score": 38},
                     {"sleep_hours": 7, "water_glasses": 7, "stress_level": 5,
                      "water_source": 0, "smog_exposure": 0, "uses_formula_cream": 1}),
        dx.SLEEP: ({"forehead_redness": 30, "cheek_redness": 32, "jawline_redness": 33,
                    "undereye_darkness": 80, "skin_roughness": 55, "spot_score": 15},
                   {"sleep_hours": 4, "water_glasses": 3, "stress_level": 7,
                    "water_source": 0, "smog_exposure": 0, "uses_formula_cream": 0}),
        dx.ACNE: ({"forehead_redness": 55, "cheek_redness": 56, "jawline_redness": 50,
                   "undereye_darkness": 35, "skin_roughness": 64, "spot_score": 78},
                  {"sleep_hours": 7, "water_glasses": 7, "stress_level": 5,
                   "water_source": 0, "smog_exposure": 1, "uses_formula_cream": 0}),
    }
    for expected, (visual, form) in prototypes.items():
        x = dx.build_features(visual, form, bundle)
        rep = dx.explain(dx.predict(bundle, x), x.iloc[0].to_dict())
        check(f"typical case -> {expected}", rep["diagnosis"] == expected,
              f"(got {rep['diagnosis']}, {rep['probability']:.0%}, {len(rep['factors'])} factors)")
        check(f"  explanation complete for {expected}",
              rep["root_cause"] and rep["factors"] and rep["advice"])
    v, f = prototypes[dx.STEROID]
    x = dx.build_features(v, f, bundle)
    rep = dx.explain(dx.predict(bundle, x), x.iloc[0].to_dict())
    check("steroid conflict flag raised", any("steroid" in fl.lower() for fl in rep["flags"]))
    red = {"forehead_redness": 100, "cheek_redness": 80, "jawline_redness": 73,
           "undereye_darkness": 39, "skin_roughness": 31, "spot_score": 30}
    x = dx.build_features(red, {**f, "uses_formula_cream": 0}, bundle)
    rep = dx.explain(dx.predict(bundle, x), x.iloc[0].to_dict())
    check("steroid without cream -> lighting / other-cause note",
          rep["diagnosis"] != dx.STEROID or any("did not report" in fl for fl in rep["flags"]),
          f"(got {rep['diagnosis']} {rep['probability']:.0%})")
    try:
        dx.build_features({"cheek_redness": 10}, f, bundle)
        check("missing inputs rejected", False)
    except ValueError:
        check("missing inputs rejected", True)
    check("certainty: clean photo + 96% -> Very sure",
          dx.overall_certainty(0.96, [])["label"] == "Very sure")
    check("certainty: glasses lower it one step",
          dx.overall_certainty(0.96, ["glasses"])["label"] == "Fairly sure")
    check("certainty: minor issues (no paper) do not lower it",
          dx.overall_certainty(0.96, ["no_paper", "partial_jawline"])["label"] == "Very sure")

    # Spot safety rule (B): healthy-looking answers + clearly spotty skin is never "Healthy".
    calm = prototypes[dx.HEALTHY][1]
    fake_healthy = [(dx.HEALTHY, 0.80), (dx.ACNE, 0.12), (dx.HORMONAL, 0.05), (dx.SLEEP, 0.03)]
    spotty = {**prototypes[dx.HEALTHY][0], "spot_score": 70}
    rep = dx.explain(fake_healthy, {**spotty, **calm})
    check("spot rule: spot score 70 + model says Healthy -> Acne Breakouts",
          rep["diagnosis"] == dx.ACNE and rep["spot_rule_applied"], f"(got {rep['diagnosis']})")
    rep = dx.explain(fake_healthy, {**prototypes[dx.HEALTHY][0], **calm})
    check("spot rule: few spots -> stays Healthy", rep["diagnosis"] == dx.HEALTHY)
    mid = {**prototypes[dx.HEALTHY][0], "spot_score": 50}
    rep = dx.explain(fake_healthy, {**mid, **calm}, looks=[("Acne", 0.7), ("Rosacea", 0.2), ("Eczema", 0.1)])
    check("spot rule: spot 50 + real-photo model says Acne 70% -> not Healthy",
          rep["diagnosis"] != dx.HEALTHY)

    # Real-photo model (E).
    vm = dx.load_visual_model()
    check("real-photo model is trained and loads", vm is not None)
    if vm is not None:
        looks = dx.visual_opinion(vm, prototypes[dx.ACNE][0])
        check("real-photo model returns 3 patterns that sum to 1",
              looks and len(looks) == 3 and abs(sum(p for _, p in looks) - 1) < 1e-6, f"({looks})")


def result_name(at):
    """The plain-language result title shown on step 3, or None."""
    for m in at.markdown:
        found = re.search(r"ds-result-name'>(.*?)</h2>", m.value)
        if found:
            return found.group(1)
    return None


def certainty(at):
    for m in at.markdown:
        found = re.search(r"ds-badge (high|moderate|low)'>(.*?)</span>", m.value)
        if found:
            return found.group(2)
    return None


def has_button(at, key):
    return any(b.key == key for b in at.button)


def submit_answers(at):
    next(b for b in at.button if "See my result" in str(b.label)).click().run()


def part_b():
    print("\nPart B - web app (headless)")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    check("landing page loads without exceptions", not at.exception, str(at.exception or ""))
    check("landing page has a Start button", has_button(at, "start_check"))
    at.button(key="start_check").click().run()
    check("Start opens step 1 and asks for a photo", any("Add a photo" in i.value for i in at.info))

    at.radio(key="w_source").set_value("Use a sample").run()
    samples = at.selectbox(key="w_sample").options
    check("sample photos listed", len(samples) >= 10, f"({len(samples)} found)")

    flow_ok = []
    for mode in ("Automatic (recommended)", "Gray-World only", "No colour correction"):
        at.radio(key="w_lighting").set_value(mode).run()
        for name in samples:
            at.selectbox(key="w_sample").set_value(name).run()
            usable = has_button(at, "next_photo")
            expected = not ("no_face" in name or "small_face" in name)
            ok = not at.exception and usable == expected
            flow_ok.append(ok)
            if not ok or mode.startswith("Automatic"):
                status = "Continue" if usable else ("error: " + at.error[0].value[:45] if at.error else "no button")
                print(f"    {'ok ' if ok else 'BAD'} {mode[:10]:<11}{name:<36}-> {status}")
    check("photo check correct for all samples in all lighting modes", all(flow_ok))

    at.radio(key="w_lighting").set_value("No colour correction").run()
    at.selectbox(key="w_sample").set_value("sample_portrait.jpg").run()
    at.button(key="next_photo").click().run()
    check("step 2 shows the questions", any("See my result" in str(b.label) for b in at.button))
    submit_answers(at)
    first = (result_name(at), certainty(at))
    check("step 3 shows a plain-language result", first[0] is not None and not at.exception, f"({first})")

    at.button(key="change_answers").click().run()
    at.slider(key="q_sleep").set_value(4)
    at.slider(key="q_water").set_value(2)
    at.select_slider(key="q_stress").set_value(9)
    submit_answers(at)
    second = (result_name(at), certainty(at))
    check("answers change the result", second != first, f"({first} -> {second})")

    at.button(key="retake").click().run()
    check("expert setting kept after moving between steps",
          at.radio(key="w_lighting").value == "No colour correction",
          f"(lighting = {at.radio(key='w_lighting').value})")

    at.checkbox(key="w_use_manual").check().run()
    at.number_input(key="w_manual_cheek_redness").set_value(85).run()
    at.number_input(key="w_manual_forehead_redness").set_value(80).run()
    at.button(key="next_photo").click().run()
    at.radio(key="q_cream").set_value("Yes")
    submit_answers(at)
    check("manual scores + cream -> steroid flag shown",
          any("steroid" in e.value.lower() for e in at.error), f"(result: {result_name(at)})")

    at.button(key="start_over").click().run()
    at.radio(key="w_source").set_value("Use a sample").run()
    at.selectbox(key="w_sample").set_value(next(s for s in samples if "no_face" in s)).run()
    check("no-face photo: error shown and no Continue button",
          at.error and not has_button(at, "next_photo"),
          f"({at.error[0].value[:50] if at.error else ''})")

    at.button(key="nav_home").click().run()
    check("Home button returns to the landing page", has_button(at, "start_check"))


if __name__ == "__main__":
    part_a()
    part_b()
    print("\nRESULT:", "PASS" if all(results) else f"FAIL ({results.count(False)} failed)")
    sys.exit(0 if all(results) else 1)
