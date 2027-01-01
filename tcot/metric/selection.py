import json
import re
def strict_json(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = value
        return result
    return json.loads(text, object_pairs_hook=unique)
AXIS_POLICY = "model_selected_dimension_and_geometry_operator"
MEASUREMENTS = {
    "dominant_3d_pca_extent": "span along the first 3D PCA direction of the visible surface",
    "secondary_3d_pca_extent": "span along the second 3D PCA direction of the visible surface",
    "minor_3d_pca_extent": "span along the third 3D PCA direction of the visible surface",
    "predicted_ground_normal_extent": "bottom-to-top span along the predicted support-plane normal",
    "predicted_ground_horizontal_pca_extent": "span along the major direction after projection onto the predicted horizontal plane",
    "predicted_ground_horizontal_transverse_extent": "horizontal span perpendicular to the projected major direction",
}
INVENTORY_PROMPT = (
    "List the recognizable object categories present in the original RGB image. "
    "This step only answers what kinds of objects are present, not which are suitable as size anchors. "
    "Use short, generic English category names and list each category only once, even if several instances appear. "
    "Include categories you can recognize without guessing uncertain objects. "
    "Do not describe individual instances, count objects, or assess visibility, occlusion, completeness or size stability. "
    "Do not output locations, boxes, object IDs, physical measurements, size priors or answers. "
    "Return JSON only in the form {\"objects\":[{\"category\":\"...\"}]}; each item contains only category. "
    "Return an empty objects list if no category can be recognized. The program assigns IDs to category entries."
)
SELECTION_PROMPT = (
    "Task: Use the RGB image, your category inventory and the measurement question to choose zero, one or two "
    "physical-size anchors. Independently choose both the object category and the physical dimension for each.\n\n"
    "A useful anchor is a familiar object subtype with a dimension that varies relatively little across its "
    "plausible instances, so that dimension can act as an approximate physical ruler. Being prominent or large "
    "in pixels does not make a dimension stable. For example: a passenger car's front-to-rear body length; "
    "an upright adult person's foot-to-top-of-head height; a street light's pole height from base to top. "
    "These are illustrative choices, not fixed sizes, a category whitelist or mandatory axis mappings. "
    "Vehicle subtypes, people's heights and poses, and street-light designs vary. Reject any unsuitable example "
    "and choose another category or dimension. Return no anchors if none is convincing.\n\n"
    "Use the image to check whether the intended dimension could plausibly be measured; detailed mask and depth "
    "quality checks happen later. Do not use the measured target/reference instance as its own ruler. "
    "An independent instance of the SAME category is allowed; mentioning a category in the question does not ban it. "
    "There is no category whitelist, blacklist or required category.\n\n"
    "Output JSON only with anchor_candidates. Each candidate must contain: "
    "category (a short English name for category-based segmentation); "
    "inventory_object_ids (IDs of the relevant CATEGORY entries, not individual instances); "
    "description (a brief subtype/appearance/location clue from the RGB image); "
    "size_axis (length, width, height, diameter or thickness); "
    "physical_axis (the intended dimension with its direction or endpoints); "
    "measurement (an executable operator from the user message); "
    "stability_reason (why this subtype's chosen dimension is relatively stable). "
    "Segmentation queries the category and may return a different instance. IDs and descriptions do not bind "
    "a specific mask; a later size prior must fit the actual segmented instance. "
    "Do not output numerical sizes, priors, scales, metric answers or answer letters."
)


def inventory_schema(max_objects):
    fields = dict(category=dict(type="string", minLength=1, maxLength=80))
    return dict(type="object", additionalProperties=False, required=["objects"], properties=dict(
        objects=dict(type="array", maxItems=max_objects, items=dict(type="object", additionalProperties=False,
                     required=list(fields), properties=fields))))


def selection_schema():
    fields = {key: dict(type="string", minLength=1, maxLength=limit) for key, limit in (
        ("category", 80), ("description", 240), ("physical_axis", 200), ("stability_reason", 320))}
    fields.update(inventory_object_ids=dict(type="array", minItems=1, items=dict(type="string", minLength=1)),
                  size_axis=dict(type="string", enum=["length", "width", "height", "diameter", "thickness"]),
                  measurement=dict(type="string", enum=list(MEASUREMENTS)))
    return dict(type="object", additionalProperties=False, required=["anchor_candidates"], properties=dict(
        anchor_candidates=dict(type="array", maxItems=2, items=dict(type="object", additionalProperties=False,
                               required=list(fields), properties=fields))))


def inventory_result(raw, max_objects):
    objects, rejected, seen = [], [], set()
    error = None
    try:
        data = strict_json(raw)
        if not isinstance(data, dict) or set(data) != {"objects"} or not isinstance(data["objects"], list) or len(data["objects"]) > max_objects:
            raise ValueError("Expected bounded objects array")
        for index, obj in enumerate(data["objects"], 1):
            try:
                if not isinstance(obj, dict) or set(obj) != {"category"}:
                    raise ValueError("Invalid inventory fields")
                category = obj["category"]
                if not isinstance(category, str) or not category.strip() or len(category) > 80:
                    raise ValueError("Invalid inventory category")
                category = category.strip()
                signature = category.casefold()
                if signature in seen:
                    continue
                seen.add(signature)
                objects.append(dict(category=category, object_id=f"inventory_{index}"))
            except ValueError as exception:
                rejected.append(dict(index=index, reason=str(exception), raw_item=obj))
    except (ValueError, TypeError) as exception:
        error = str(exception)
    return dict(raw=raw, objects=objects, rejected_items=rejected, parse_error=error,
                status="invalid_inventory" if error else "described")


def parse_candidates(raw, objects):
    data = strict_json(raw)
    if not isinstance(data, dict) or set(data) != {"anchor_candidates"} or not isinstance(data["anchor_candidates"], list) or len(data["anchor_candidates"]) > 2:
        raise ValueError("Expected zero to two anchor_candidates")
    fields = selection_schema()["properties"]["anchor_candidates"]["items"]["properties"]
    ids = {obj["object_id"] for obj in objects}
    candidates, rejected, seen = [], [], set()
    for index, item in enumerate(data["anchor_candidates"], 1):
        try:
            if not isinstance(item, dict) or set(item) != set(fields):
                raise ValueError("Invalid anchor fields")
            for key in ("category", "description", "physical_axis", "stability_reason"):
                if not isinstance(item[key], str) or not item[key].strip() or len(item[key]) > fields[key]["maxLength"]:
                    raise ValueError("Invalid " + key)
            refs = item["inventory_object_ids"]
            if (not isinstance(refs, list) or not refs or any(not isinstance(ref, str) or ref not in ids for ref in refs)
                    or len(set(refs)) != len(refs)):
                raise ValueError("Invalid inventory identity references")
            if item["size_axis"] not in fields["size_axis"]["enum"] or item["measurement"] not in MEASUREMENTS:
                raise ValueError("Unsupported dimension or geometry operator")
            signature = (tuple(refs), item["category"].casefold().strip(), item["physical_axis"], item["measurement"])
            if signature in seen:
                raise ValueError("Exact duplicate selection")
            seen.add(signature)
            candidates.append(dict(item, selection_id=f"anchor_{index}"))
        except (ValueError, TypeError) as exception:
            rejected.append(dict(index=index, reason=str(exception), raw_item=item))
    return candidates, rejected


PCA_MEASUREMENTS = {key: value for key, value in MEASUREMENTS.items() if key in (
    "dominant_3d_pca_extent", "secondary_3d_pca_extent", "minor_3d_pca_extent")}
PCA_PROMPT = (
    "Use the RGB image, your category inventory and the measurement question to independently choose zero, one "
    "or two physical-size anchors. This is a UAV top-down or oblique aerial view. Choose both the object category "
    "and a relatively stable physical dimension that the visible segmented surface could actually represent.\n\n"
    "A useful anchor has a recognizable subtype whose chosen dimension varies relatively little across plausible "
    "instances. Being fixed in place, visually large or familiar does not establish size stability. For example, "
    "the front-to-rear body length or side-to-side body width of a recognizable passenger car may be useful when "
    "the relevant body span is visible. This is an illustration, not a whitelist, fixed prior or mandatory axis rule. "
    "You may choose any inventory category or return no anchors. Do not use the measured target/reference instance "
    "as its own ruler; an independent instance of the same category is allowed.\n\n"
    "Only the three listed 3D PCA operators are available; none uses a ground plane. PCA axes are ordered by "
    "visible-point variance, not by physical length, width or height. Prefer a major or secondary direction only "
    "when it plausibly corresponds to your intended physical span. The minor direction may mostly reflect depth "
    "noise or surface relief on a nearly planar mask; use it only when a genuine physical thickness or other "
    "matching dimension is visibly supported. Do not infer hidden dimensions from an operator's name.\n\n"
    "A roof mask is not automatically the full building footprint or base-to-roof height. A tree-crown mask does "
    "not automatically provide tree height, and a vehicle's visible surface may not reveal its full height. "
    "Name the actual visible dimension and explain both its subtype-specific stability and its plausible "
    "correspondence to the chosen PCA direction. Reject uncertain size references instead of inventing dimensions. "
    "Detailed mask/depth quality checks happen later.\n\n"
    "Return JSON only with anchor_candidates. Each candidate contains category (short English segmentation query), "
    "inventory_object_ids (category-entry IDs, not instance bindings), description (visible subtype/appearance/location), "
    "size_axis (length, width, height, diameter or thickness), physical_axis (precise dimension and endpoints), "
    "measurement (one of the three listed operators), and stability_reason (stability and dimension-to-geometry "
    "justification). Segmentation queries the category and may return another instance; IDs and descriptions do "
    "not guarantee a specific mask. A later prior must match the actual instance and the same physical dimension. "
    "Do not output numerical sizes, priors, scales, answers or answer letters."
)
FORMAT_PROMPT = (
    "Output contract: inventory_object_ids contains only object_id values copied VERBATIM from the supplied "
    "inventory. Never put category names, field names, explanations or punctuation in that array. "
    "Do not repeat IDs; reference only the category entries needed for the chosen anchor. "
    "Keep descriptions and reasons concise. Finish the JSON document; do not repeat strings to fill space. "
    "No suitable anchor: return exactly {\"anchor_candidates\":[]}. "
    "Format example only, not an anchor recommendation: if an example inventory were "
    "[{\"object_id\":\"inventory_1\",\"category\":\"car\"}], a possible output shape would be "
    "{\"anchor_candidates\":[{\"category\":\"car\",\"description\":\"independent visible passenger car\","
    "\"physical_axis\":\"front-to-rear body span\",\"stability_reason\":\"recognizable subtype and visible body span\","
    "\"inventory_object_ids\":[\"inventory_1\"],\"size_axis\":\"length\",\"measurement\":\"dominant_3d_pca_extent\"}]}. "
    "Use YOUR actual inventory and image, not this example; all categories remain open."
)


def proposal_schema(inventory, profile):
    schema = selection_schema()
    if profile == 'inventory_v6':
        return schema
    ids = [item['object_id'] for item in inventory['objects']]
    candidates = schema['properties']['anchor_candidates']
    fields = candidates['items']['properties']
    if profile == 'pca':
        fields['measurement']['enum'] = list(PCA_MEASUREMENTS)
    if ids:
        fields['inventory_object_ids'] = dict(type='array', minItems=1, maxItems=len(ids), uniqueItems=True,
            items=dict(type='string', minLength=1, maxLength=max(map(len, ids)), enum=ids))
    else:
        candidates['maxItems'] = 0
        fields['inventory_object_ids'] = dict(type='array', maxItems=0, items=dict(type='string'))
    return schema


def messages(image, question, inventory, profile='inventory_v6'):
    stem = re.split(r"\n\s*(?:\([A-D]\)|[A-D][.):])\s*", question, maxsplit=1)[0].replace("<image>", "").strip()
    if profile == 'pca':
        return [dict(role='system', content=[dict(type='text', text=PCA_PROMPT + '\n\n' + FORMAT_PROMPT)]),
                dict(role='user', content=[dict(type='image', image=image), dict(type='text', text=
                    'Image-only category inventory (IDs identify categories, not instances):\n' +
                    json.dumps(dict(objects=inventory['objects']), ensure_ascii=False) +
                    '\n\nExecutable PCA operators (not category restrictions):\n' + json.dumps(PCA_MEASUREMENTS) +
                    '\n\nMeasurement question (do not answer):\n' + stem)])]
    system = SELECTION_PROMPT if profile == 'inventory_v6' else SELECTION_PROMPT + '\n\n' + FORMAT_PROMPT
    return [dict(role="system", content=[dict(type="text", text=system)]),
            dict(role="user", content=[dict(type="image", image=image), dict(type="text", text=
                "Your image-only category inventory (object_id identifies a category entry, not an instance):\n" +
                json.dumps(dict(objects=inventory["objects"]), ensure_ascii=False) +
                "\n\nExecutable geometry operators (not category restrictions):\n" + json.dumps(MEASUREMENTS) +
                "\nGeometry guidance: PCA directions are ordered by variance, not automatically physical length, width or height. " +
                "Choose an operator only when its direction plausibly matches the intended dimension. " +
                "Ground-normal extent measures upright height, not the length of a tilted object. " +
                "Ground-dependent operators require a reliable estimated plane; failure does not substitute another axis." +
                "\n\nMeasurement question (do not answer):\n" + stem)])]
def axis_rule(candidate):
    if candidate["measurement"] not in MEASUREMENTS:
        raise ValueError("Unsupported model-selected geometry operator")
    return dict(physical_axis=candidate["physical_axis"], measurement=candidate["measurement"],
                size_axis=candidate["size_axis"], source=AXIS_POLICY,
                assumption="Match the actual segmented instance and this model-selected dimension: " +
                           candidate["physical_axis"] + ". Geometry: " + MEASUREMENTS[candidate["measurement"]] +
                           ". Visual stability justification: " + candidate["stability_reason"])
