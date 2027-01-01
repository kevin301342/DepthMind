"""Inference orchestration; predictions and answers are never replaced by ground truth."""
from __future__ import annotations

import drope.baseline as baseline
import tcot.metric.fusion as fusion
import tcot.metric.reports as reports
import tcot.metric.selection as selection
import tcot.relation.vertical_fusion as vertical_fusion
import tcot.relation.vertical_geometry as vertical_geometry
from tcot.relation.contracts import task_evidence_view
from tcot.relation.prompts import answer_messages, has_effective_evidence, initial_messages
from tcot.schema import TaskSpec, decode_request


def infer(runtime, image, sample, tool, model_depth, entry='auto'):
    mode = sample['answer_mode']
    stem = sample['question']
    question = sample['mcq_question'] if mode == 'mcq' else stem
    output = dict(id=sample['id'], image=sample['image'], selected_tool=None, anchors_used=0)

    def generate(messages, budget, schema=None):
        return runtime.generate(messages, budget, model_depth, json_schema=schema, metric_stop=True)

    def direct():
        original = sample.get('baseline_question', question) if mode == 'freeform' else question
        return runtime.generate_baseline(baseline.messages(image, original, mode), baseline.BASELINE_TOKENS[mode], model_depth)

    def fallback(reason, draft=None):
        metric_entry = entry == 'metric' or (entry == 'auto' and output['selected_tool'] == 'metric')
        complete = metric_entry and (mode == 'freeform' or sample['dataset'] == 'uavscenes' or runtime.model_type == 'qwen3_vl')
        if draft is not None:
            answer = draft
        elif complete:
            from tcot.relation.prompts import ANSWER_STYLE_PROMPT
            messages = baseline.messages(image, question, 'freeform')
            messages[0]['content'].append(dict(type='text', text=ANSWER_STYLE_PROMPT))
            if mode == 'mcq':
                messages[-1]['content'].append(dict(type='text', text='Output only the single correct option letter A, B, C or D.'))
            answer = generate(messages, 32 if mode == 'mcq' else 256)
        else:
            answer = direct()
        return dict(output, branch='direct', reason=reason, answer=answer,
                    fallback_profile='complete_baseline_answer' if complete else 'drope_direct_context_v1')

    if entry == 'drope':
        return dict(output, branch='direct', answer=direct())
    routing = initial_messages(image, stem)
    raw_call = generate(routing, 128)
    try:
        choice = decode_request(raw_call)['name']
    except ValueError:
        return fallback('unparsed router output')
    output['selected_tool'] = choice
    if entry != 'auto' and choice != entry:
        return fallback('tool not enabled in this entry')
    if choice == 'relation':
        draft = direct()
        evidence, overlay = tool.run(sample['rgb_path'], image, {'name':'relation'}, sample=sample)
        if overlay is not None:
            overlay.close()
        output['tool_status'] = evidence.get('status')
        if evidence.get('status') != 'ok':
            return fallback('strict_tool_cues_requires_ok', draft)
        if not evidence.get('task'):
            return fallback('unresolved relation', draft)
        spec = TaskSpec(**evidence['task'])
        view = task_evidence_view(spec, evidence)
        usable = has_effective_evidence(view)
        answer = draft
        if usable:
            final = answer_messages(routing, raw_call, image, question, spec, evidence, draft_answer=draft,
                                    legacy_depth_rules=runtime.model_type == 'qwen3_vl')
            answer = runtime.generate(final, 256, model_depth)
        branch = 'relation' if usable else 'direct'
        objects = evidence.get('objects', [])
        prompts = {o['role']:o['description'] for o in objects}
        if (runtime.model_type == 'qwen3_vl' and spec.intent == 'vertical_position' and not spec.reference_is_camera
                and spec.frame in ('ground','camera','unspecified') and len(objects) == 2
                and set(prompts) == {'subject','reference'} and all(o.get('nonempty_mask_count',len(o.get('instances', []))) for o in objects)
                and vertical_geometry.vertical_question(stem, prompts)):
            vertical = tool.vertical_stage_evidence(sample, evidence['tool_request']) if evidence['status'] == 'ok' else {}
            if vertical.get('status') == 'ok':
                prompt = vertical_fusion.build_vertical_prompt(question, draft, vertical)
                msgs = [dict(role='system',content=[dict(type='text',text=vertical_fusion.SPATIAL_SYSTEM)]),
                        dict(role='user',content=[dict(type='image',image=image),dict(type='text',text=prompt)])]
                answer, status = vertical_fusion.resolve_spatial_answer(generate(msgs,512), draft, answer)
                branch = 'direct' if status == 'invalid_answer' else 'relation_vertical'
            else:
                answer, branch = draft, 'direct'
        return dict(output, answer=answer, branch=branch, draft=draft, intent=spec.intent,
                    cue_kinds=[o['kind'] for o in view['observations']], tool_status=evidence['status'])

    if sample['dataset'] == 'uavscenes':
        profile = 'pca'
    else:
        profile = 'six' if runtime.model_type == 'qwen3_5' else 'inventory_v6'
    output['anchor_profile'] = profile
    inventory_request = ('List the recognizable object categories in this image, once per category.'
                         if profile == 'inventory_v6' else 'List recognizable object categories, once per category.')
    inventory_prompt = [dict(role='system',content=[dict(type='text',text=selection.INVENTORY_PROMPT)]),
        dict(role='user',content=[dict(type='image',image=image),dict(type='text',text=inventory_request)])]
    inventory_raw = runtime.generate(inventory_prompt,4096,model_depth,json_schema=selection.inventory_schema(64),
                                     metric_stop=True,selection=True)
    inventory = selection.inventory_result(inventory_raw,64)
    if inventory['parse_error'] or not inventory['objects']:
        return fallback('no usable image inventory')
    proposed = runtime.generate(selection.messages(image, stem, inventory, profile),1024,model_depth,
                                json_schema=selection.proposal_schema(inventory, profile),metric_stop=True,selection=True)
    try:
        choices, _ = selection.parse_candidates(proposed, inventory['objects'])
        if profile == 'pca' and any(a['measurement'] not in selection.PCA_MEASUREMENTS for a in choices):
            raise ValueError('Unexpected non-PCA operator for UAVScenes')
        if not choices:
            return fallback('no proposed category and dimension')
        evidence = tool.metric(image, choices)
        visual_prior = sample['dataset'] == 'open3dvqa' and mode == 'mcq'
        schema = fusion.prior_schema(evidence['anchors'], visual=visual_prior)
        if visual_prior:
            output['prior_profile'] = 'visual_candidates_v2'
            priors = generate(fusion.visual_prior_messages(image, evidence), 512, schema)
        elif sample['dataset'] == 'open3dvqa':
            output['prior_profile'] = 'class_axis_rgb_v1'
            priors = generate(fusion.prior_messages(evidence, image=image), 512, schema)
        else:
            output['prior_profile'] = 'class_axis_only_v1'
            priors = runtime.generate(fusion.prior_messages(evidence), 512, None, text_only=True,
                                      metric_stop=True, json_schema=schema)
        parsed = fusion.parse_priors(priors, evidence['anchors'], visual=visual_prior)
    except (ValueError, KeyError) as exc:
        from tcot.relation.offline import AssetIdentityError
        if isinstance(exc, AssetIdentityError):
            raise
        return fallback('invalid metric evidence or prior: ' + type(exc).__name__)
    anchors = [dict(a,model_prior_size_m=p['size_m'],prior_reason=p['reason'])
               for a,p in zip(evidence['anchors'],parsed) if p['size_m'] is not None]
    if not anchors:
        return fallback('model declined all candidate priors')
    evidence = dict(evidence, anchors=anchors)
    numeric = mode == 'mcq' and sample['dataset'] == 'open3dvqa'
    if numeric:
        msgs, schema = fusion.fusion_final_messages(image, question, evidence), reports.final_report_schema(evidence)
    else:
        msgs = fusion.final_messages(image, question, mode, evidence, 'fixed_interval_left_closed_right_open')
        schema = reports.report_schema(evidence,mode)
    raw = generate(msgs,1024 if numeric else 768,schema)
    try:
        answer, trace = reports.parse_final_report(raw,evidence) if numeric else reports.parse_report(raw,evidence,mode)
    except (ValueError, TypeError, KeyError) as exc:
        answer, trace = '', dict(status='invalid',reason=str(exc),raw_output=raw)
    return dict(output, branch='metric', answer=answer, anchors_used=len(anchors), evidence=evidence, report=trace)
