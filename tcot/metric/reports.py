from __future__ import annotations

import copy
import json
import math

import numpy as np

def finite(value, *, positive=False):
    try:
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and (value > 0 if positive else value >= 0))
    except OverflowError:
        return False


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate report key: " + key)
        result[key] = value
    return result


def geometric_scale(values):
    scale = math.exp(sum(math.log(value) for value in values) / len(values))
    if not finite(scale, positive=True):
        raise ValueError("Nonfinite aggregate scale")
    return scale
FINAL_SELECTION_PROFILE = "model_explicit_absolute_differences_verified"


def final_report_schema(evidence):
    schema = report_schema(evidence, "mcq")
    comparison = dict(type="object", additionalProperties=False,
        required=["letter", "value", "absolute_difference", "verified_absolute_difference"],
        properties=dict(letter=dict(type="string", enum=["A", "B", "C", "D"]),
            value=dict(type="number", minimum=0), absolute_difference=dict(type="number", minimum=0),
            verified_absolute_difference=dict(type="number", minimum=0)))
    schema["required"] = schema["required"][:-1] + ["verified_estimate", "option_comparisons", "answer"]
    answer = schema["properties"].pop("answer")
    schema["properties"].update(verified_estimate=dict(type="number", minimum=0),
        option_comparisons=dict(type="array", minItems=4, maxItems=4, items=comparison), answer=answer)
    return schema


def final_report_instructions(evidence):
    return (report_instructions(evidence, "mcq").replace(
        '"calibrated_estimate":1.0,"answer":"..."',
        '"calibrated_estimate":1.0,"verified_estimate":1.0,"option_comparisons":'
        '[{"letter":"A","value":1.0,"absolute_difference":1.0,"verified_absolute_difference":1.0},'
        '{"letter":"B","value":1.0,"absolute_difference":1.0,"verified_absolute_difference":1.0},'
        '{"letter":"C","value":1.0,"absolute_difference":1.0,"verified_absolute_difference":1.0},'
        '{"letter":"D","value":1.0,"absolute_difference":1.0,"verified_absolute_difference":1.0}],"answer":"..."')
        + " Output fields in the displayed order: calculate and verify the estimate, report every original option "
        "in A, B, C, D order with both independently calculated differences, then output answer last. "
        "All displayed numbers are schema placeholders, not option values or calculated differences.")


def parse_final_report(raw, evidence):
    report = json.loads(raw, object_pairs_hook=unique_object)
    base_keys = {"anchors", "scale_s", "scale_power", "raw_target_measurement", "calibrated_estimate", "answer"}
    if not isinstance(report, dict) or set(report) != base_keys | {"verified_estimate", "option_comparisons"}:
        raise ValueError("Invalid explicit final report fields")
    rows = report["option_comparisons"]
    if not finite(report["verified_estimate"]) or not isinstance(rows, list) or len(rows) != 4:
        raise ValueError("Invalid explicit estimate verification or option count")
    for letter, row in zip("ABCD", rows):
        if (not isinstance(row, dict) or set(row) != {"letter", "value", "absolute_difference", "verified_absolute_difference"}
                or row["letter"] != letter or any(not finite(row[key]) for key in
                    ("value", "absolute_difference", "verified_absolute_difference"))):
            raise ValueError("Invalid explicit option fields or original letter order")
    answer, trace = parse_report(json.dumps({key: report[key] for key in base_keys}), evidence, "mcq")
    trace.update(profile=FINAL_SELECTION_PROFILE, model_report=copy.deepcopy(report))
    estimate = report["calibrated_estimate"]
    trace["selection_checks"] = dict(
        verified_estimate_matches_report=math.isclose(report["verified_estimate"], estimate, rel_tol=1e-6, abs_tol=1e-8),
        reported_differences_match=[math.isclose(row["absolute_difference"], abs(row["value"] - estimate),
                                              rel_tol=1e-6, abs_tol=1e-8) for row in rows],
        verified_differences_match=[math.isclose(row["verified_absolute_difference"], abs(row["value"] - estimate),
                                              rel_tol=1e-6, abs_tol=1e-8) for row in rows],
        answer_matches_reported_minimum=rows["ABCD".index(answer)]["absolute_difference"] <=
            min(row["absolute_difference"] for row in rows),
        used_for_scoring_or_answer_correction=False)
    return answer, trace


def report_schema(evidence, mode):
    ids = [a["id"] for a in evidence["anchors"]]
    number = dict(type="number", exclusiveMinimum=0)
    return dict(type="object", additionalProperties=False,
        required=["anchors", "scale_s", "scale_power", "raw_target_measurement", "calibrated_estimate", "answer"],
        properties=dict(
            anchors=dict(type="array", minItems=len(ids), maxItems=len(ids), items=dict(type="object",
                additionalProperties=False, required=["id", "prior_size_m", "raw_extent", "s_i"],
                properties=dict(id=dict(type="string", enum=ids), prior_size_m=number, raw_extent=number, s_i=number))),
            scale_s=number, scale_power=dict(type="integer", enum=[1, 3]),
            raw_target_measurement=dict(type="number", minimum=0), calibrated_estimate=dict(type="number", minimum=0),
            answer=dict(type="string", enum=["A", "B", "C", "D"]) if mode == "mcq" else dict(type="string", minLength=1)))


def report_instructions(evidence, mode):
    answer = "the single option letter A, B, C or D" if mode == "mcq" else "the concise complete numeric answer with requested objects and units"
    return ("\nOutput only one JSON parameter report, no prose or markdown. Use exactly these keys: "
            '{"anchors":[{"id":"listed ID","prior_size_m":1.0,"raw_extent":1.0,"s_i":1.0}],'
            '"scale_s":1.0,"scale_power":1,"raw_target_measurement":1.0,"calibrated_estimate":1.0,"answer":"..."}. '
            "The numbers in this schema are placeholders, not size priors. Report every supplied anchor ID exactly once, "
            "copy its provided model_prior_size_m without inventing a new prior, and report the raw extent used in your calculation. "
            "s_i = prior_size_m/raw_extent; scale_s is the geometric mean of the one or two s_i. "
            "Use scale_power=3 for volume and 1 otherwise; calibrated_estimate = raw_target_measurement * scale_s^scale_power. "
            "Report parameters for this answer, not an unrelated calculation. The answer field must contain " + answer + ".")


def parse_report(raw, evidence, mode):
    report = json.loads(raw, object_pairs_hook=unique_object)
    expected = {a["id"]: a for a in evidence["anchors"]}
    keys = {"anchors", "scale_s", "scale_power", "raw_target_measurement", "calibrated_estimate", "answer"}
    if not isinstance(report, dict) or set(report) != keys or not isinstance(report["anchors"], list):
        raise ValueError("Invalid report fields")
    seen = set()
    for row in report["anchors"]:
        if (not isinstance(row, dict) or set(row) != {"id", "prior_size_m", "raw_extent", "s_i"}
                or not isinstance(row["id"], str) or row["id"] not in expected or row["id"] in seen
                or any(not finite(row[key], positive=True) for key in ("prior_size_m", "raw_extent", "s_i"))):
            raise ValueError("Invalid report anchor ID or parameters")
        seen.add(row["id"])
    if seen != set(expected):
        raise ValueError("Missing report anchor")
    if (not finite(report["scale_s"], positive=True) or type(report["scale_power"]) is not int
            or report["scale_power"] not in (1, 3) or not finite(report["raw_target_measurement"])
            or not finite(report["calibrated_estimate"]) or not isinstance(report["answer"], str)
            or not report["answer"].strip() or mode == "mcq" and report["answer"] not in ("A", "B", "C", "D")):
        raise ValueError("Invalid report scale or answer")
    checks = []
    try:
        for row in report["anchors"]:
            anchor = expected[row["id"]]
            checks.append(dict(id=row["id"], prior_matches_supplied=math.isclose(row["prior_size_m"], anchor["model_prior_size_m"], rel_tol=1e-6),
                s_i_matches_reported_ratio=math.isclose(row["s_i"], row["prior_size_m"] / row["raw_extent"], rel_tol=1e-6),
                raw_extent_matches_supplied=(math.isclose(row["raw_extent"], anchor["raw_extent"], rel_tol=1e-6)
                                             if "raw_extent" in anchor else None)))
        reference = geometric_scale([row["s_i"] for row in report["anchors"]])
        arithmetic = dict(anchors=checks, scale_matches_geometric_mean=math.isclose(report["scale_s"], reference, rel_tol=1e-6),
            power_matches_intent=report["scale_power"] == (3 if evidence["intent"] == "volume" else 1),
            estimate_matches_reported_formula=math.isclose(report["calibrated_estimate"],
                report["raw_target_measurement"] * report["scale_s"] ** report["scale_power"], rel_tol=1e-6),
            raw_target_matches_supplied=(math.isclose(report["raw_target_measurement"], evidence["raw_target_measurement"], rel_tol=1e-6)
                                         if "raw_target_measurement" in evidence else None),
            comparison_relative_tolerance=1e-6, used_for_scoring_or_answer_correction=False)
    except (ValueError, OverflowError) as error:
        arithmetic = dict(anchors=checks, status="unavailable", reason=str(error), used_for_scoring_or_answer_correction=False)
    return report["answer"], dict(status="parsed", source="model_reported_parameters_not_hidden_reasoning",
                                  model_report=copy.deepcopy(report), arithmetic_checks=arithmetic)
