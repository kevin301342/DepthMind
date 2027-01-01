from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def validate_model_mode(adapter_path, mode):
    if mode == "drope":
        from drope.rotary import read_depth_config

        if not adapter_path or not (Path(adapter_path) / "uav_depth_rope.pt").is_file():
            raise ValueError("DRoPE requires an adapter with its saved depth state")
        return read_depth_config(adapter_path)
    if mode != "rgb":
        raise ValueError(f"Unsupported model mode: {mode}")
    if adapter_path and (Path(adapter_path) / "uav_depth_rope_config.json").exists():
        raise ValueError("Do not silently use a DRoPE adapter as an RGB-only model")
    return None


def tool_prefix(messages):
    from tcot.relation.prompts import TOOL_PREFILL

    last = messages[-1]
    if last["role"] == "assistant" and last["content"] == [{"type": "text", "text": TOOL_PREFILL}]:
        return TOOL_PREFILL
    return ""


def template_arguments(messages, model_type):
    prefix = tool_prefix(messages)
    args = dict(tokenize=True, add_generation_prompt=not bool(prefix), return_dict=True, return_tensors="pt")
    if prefix:
        args["continue_final_message"] = True
    if model_type == "qwen3_5":
        args["enable_thinking"] = False
    return args


def decode_response(processor, tokens, prefix=""):
    text = processor.batch_decode(tokens, skip_special_tokens=not bool(prefix), clean_up_tokenization_spaces=False)[0]
    if prefix:
        for token in processor.tokenizer.all_special_tokens:
            if token not in {"<tool_call>", "</tool_call>"}:
                text = text.replace(token, "")
        text = prefix + text
    return text.strip()


def tool_parser(prefix, max_objects=4, alphabet=None, propose_anchors=False):
    from lmformatenforcer import CharacterLevelParser, CharacterLevelParserConfig, JsonSchemaParser, SequenceParser, StringParser
    from tcot.schema import tool_request_schema

    class ToolCallParser(CharacterLevelParser):
        def __init__(self, parser):
            super().__init__()
            self.parser = parser

        def add_character(self, character):
            return ToolCallParser(self.parser.add_character(character))

        def get_allowed_characters(self):
            return self.parser.get_allowed_characters()

        def can_end(self):
            return self.parser.can_end()

        def shortcut_key(self):
            if isinstance(self.parser, SequenceParser) and not self.parser.parsers[0].can_end():
                return self.parser.parsers[0].shortcut_key()
            return self.parser.shortcut_key()

        def cache_key(self):
            return self.parser.cache_key()

    if not prefix.startswith("<tool_call>"):
        raise ValueError("Tool generation requires the actual assistant tool prefix")
    config = CharacterLevelParserConfig(force_json_field_order=True, max_consecutive_whitespaces=1)
    if alphabet is not None:
        config.alphabet = alphabet
    parser = JsonSchemaParser(tool_request_schema(max_objects, propose_anchors), config)
    for character in prefix[len("<tool_call>"):]:
        if character not in parser.get_allowed_characters():
            raise ValueError("Assistant prefill does not match the tool schema")
        parser = parser.add_character(character)
    return ToolCallParser(SequenceParser([parser, StringParser("</tool_call>")]))


def format_enforcer_transformers():
    """Bridge LMFE 0.11.3's legacy tokenizer import to the public Transformers API."""
    from importlib import import_module
    from transformers import PreTrainedTokenizerBase

    legacy = import_module("transformers.tokenization_utils")
    if not hasattr(legacy, "PreTrainedTokenizerBase"):
        legacy.PreTrainedTokenizerBase = PreTrainedTokenizerBase
    try:
        return import_module("lmformatenforcer.integrations.transformers")
    except ModuleNotFoundError as error:
        if error.name == "lmformatenforcer":
            raise ImportError("Tool generation requires: python -m pip install lm-format-enforcer==0.11.3") from error
        raise
    except ImportError as error:
        raise ImportError(f"lm-format-enforcer Transformers integration failed to import: {error}") from error


def tool_generation_arguments(tokenizer_data, prefix, max_objects=4, propose_anchors=False):
    integration = format_enforcer_transformers()

    parser = tool_parser(prefix, max_objects, tokenizer_data.tokenizer_alphabet, propose_anchors)
    return dict(
        prefix_allowed_tokens_fn=integration.build_transformers_prefix_allowed_tokens_fn(tokenizer_data, parser),
        eos_token_id=tokenizer_data.eos_token_id,
        forced_eos_token_id=None,
        num_beams=1,
    )


def metric_stop_arguments(model, processor, model_type):
    if model_type != "qwen3_5":
        return {}
    tokenizer = processor.tokenizer
    turn_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(turn_end, int) or turn_end < 0 or tokenizer.convert_ids_to_tokens(turn_end) != "<|im_end|>":
        raise ValueError("Qwen3.5 tokenizer must define a valid <|im_end|> token")
    configured = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    stop_ids = [configured] if isinstance(configured, int) else list(configured or [])
    stop_ids.extend([turn_end, tokenizer.eos_token_id])
    return dict(eos_token_id=list(dict.fromkeys(value for value in stop_ids if isinstance(value, int) and value >= 0)))


def json_generation_arguments(tokenizer_data, schema, stop_arguments=None):
    from lmformatenforcer import CharacterLevelParserConfig, JsonSchemaParser

    integration = format_enforcer_transformers()
    config = CharacterLevelParserConfig(force_json_field_order=True, max_consecutive_whitespaces=1)
    config.alphabet = tokenizer_data.tokenizer_alphabet
    parser = JsonSchemaParser(schema, config)
    eos = tokenizer_data.eos_token_id
    if stop_arguments:
        ids = [eos] if isinstance(eos, int) else list(eos or [])
        stops = stop_arguments.get("eos_token_id", [])
        ids.extend([stops] if isinstance(stops, int) else stops)
        eos = list(dict.fromkeys(value for value in ids if isinstance(value, int) and value >= 0))
    return dict(prefix_allowed_tokens_fn=integration.build_transformers_prefix_allowed_tokens_fn(tokenizer_data, parser),
                eos_token_id=eos, forced_eos_token_id=None, num_beams=1)


@dataclass
class Runtime:
    model: object
    processor: object
    model_type: str
    vision: object = None
    depth_config: dict = None
    max_objects: int = 4
    tokenizer_data: object = None
    propose_anchors: bool = False
    baseline_processor: object = None

    @classmethod
    def load(cls, model_path, adapter_path=None, mode="rgb", max_pixels=1003520, max_objects=4, propose_anchors=False, device_map="auto", baseline_context=False):
        if propose_anchors:
            raise ValueError("Anchor proposals are retired under the name-only tool protocol")
        config = validate_model_mode(adapter_path, mode)
        from transformers import AutoModelForImageTextToText, AutoProcessor
        integration = format_enforcer_transformers()

        processor_path = adapter_path if adapter_path and (Path(adapter_path) / "tokenizer_config.json").is_file() else model_path
        processor = AutoProcessor.from_pretrained(processor_path, trust_remote_code=True)
        baseline_processor = None
        if baseline_context:
            if mode != "drope":
                raise ValueError("Baseline context requires DRoPE")
            baseline_processor = AutoProcessor.from_pretrained(processor_path, trust_remote_code=True)
        tokenizer_data = integration.build_token_enforcer_tokenizer_data(processor.tokenizer)
        processor.image_processor.size["longest_edge"] = max_pixels
        if hasattr(processor.image_processor, "max_pixels"):
            processor.image_processor.max_pixels = max_pixels
        model = AutoModelForImageTextToText.from_pretrained(
            model_path, torch_dtype="auto", device_map=device_map, trust_remote_code=True,
        )
        model_type = model.config.model_type
        if model_type not in {"qwen3_vl", "qwen3_5"}:
            raise ValueError("Relation runtime supports Qwen3-VL and Qwen3.5")
        if mode == 'drope':
            expected_dim = {'qwen3_vl': 16, 'qwen3_5': 8}[model_type]
            if config.get('depth_num_bins') != 128 or config.get('depth_rope_dim') != expected_dim:
                import warnings
                warnings.warn(f'Non-reference DRoPE adapter: the reported {model_type} configuration uses '
                              f'128 depth bins and depth_rope_dim={expected_dim}.', stacklevel=2)
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
        vision = None
        if mode == "drope":
            from drope.rotary import attach_visual_depth_rope

            vision = attach_visual_depth_rope(model, config, adapter_path)
        model.eval()
        print(f"Model placement ({device_map}): {getattr(model, 'hf_device_map', {})}", flush=True)
        return cls(model, processor, model_type, vision, config, max_objects, tokenizer_data, propose_anchors, baseline_processor)

    def generate_baseline(self, messages, max_new_tokens, depth_path=None):
        from dataclasses import replace

        if self.baseline_processor is None or self.depth_config is None:
            raise ValueError("Load the DRoPE runtime with baseline_context=True")
        return replace(self, processor=self.baseline_processor, tokenizer_data=None).generate(
            messages, max_new_tokens, depth_path, metric_stop=True)

    def generate(self, messages, max_new_tokens, depth_path=None, *, json_schema=None, metric_stop=False, text_only=False, selection=False):
        import torch
        if selection:
            from copy import deepcopy
            from dataclasses import replace
            if not hasattr(self, '_selection_processor'):
                self._selection_processor = deepcopy(self.processor)
                image_processor = self._selection_processor.image_processor
                image_processor.size['longest_edge'] = 1003520
                if hasattr(image_processor, 'max_pixels'):
                    image_processor.max_pixels = 1003520
            return replace(self, processor=self._selection_processor).generate(
                messages, max_new_tokens, depth_path, json_schema=json_schema, metric_stop=metric_stop, text_only=text_only)

        image_count = sum(part["type"] == "image" for message in messages for part in message["content"])
        if text_only:
            if depth_path is not None or any(part["type"] != "text" for message in messages for part in message["content"]):
                raise ValueError("Text-only recall forbids images, depth and other non-text inputs")
        elif image_count != 1:
            raise ValueError("Use exactly one original or same-canvas annotated image per context")
        prefix = tool_prefix(messages)
        template_args = template_arguments(messages, self.model_type)
        generation_args = metric_stop_arguments(self.model, self.processor, self.model_type) if metric_stop else {}
        if prefix and json_schema is not None:
            raise ValueError("Tool-prefill and prior JSON constraints are separate generation modes")
        if prefix or json_schema is not None:
            if self.tokenizer_data is None:
                integration = format_enforcer_transformers()
                self.tokenizer_data = integration.build_token_enforcer_tokenizer_data(self.processor.tokenizer)
            generation_args = (tool_generation_arguments(self.tokenizer_data, prefix, self.max_objects, self.propose_anchors)
                               if prefix else json_generation_arguments(self.tokenizer_data, json_schema, generation_args))
        with torch.inference_mode():
            inputs = self.processor.apply_chat_template(messages, **template_args).to(self.model.device)
            hook, target, calls = None, None, []
            if self.vision is not None and not text_only:
                from drope.rotary import ordered_depth_bins

                if not depth_path or not Path(depth_path).is_file():
                    raise FileNotFoundError("Missing model DRoPE depth; cannot fall back to RGB")
                target = self.vision.rotary_pos_emb if self.model_type == "qwen3_5" else self.vision
                injection_count = getattr(target, "_depthmind_injection_count", 0)

                def inject(vision, args, kwargs):
                    grids = kwargs.get("grid_thw", args[1] if len(args) > 1 else None)
                    target._pending_depth_rope_bins = ordered_depth_bins([depth_path], grids, self.depth_config)
                    calls.append(grids.tolist())

                hook = self.vision.register_forward_pre_hook(inject, with_kwargs=True)
            try:
                output = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, **generation_args)
                if self.vision is not None and not text_only:
                    if not calls:
                        raise RuntimeError("DRoPE vision hook did not execute")
                    if self.model_type == "qwen3_5" and getattr(target, "_depthmind_injection_count", 0) <= injection_count:
                        raise RuntimeError("Qwen3.5 rotary depth injection did not execute")
                return decode_response(self.processor, output[:, inputs["input_ids"].shape[1]:], prefix)
            finally:
                if hook is not None:
                    hook.remove()
                    target._pending_depth_rope_bins = None
                    from drope.rotary import _load_and_bin_depth

                    _load_and_bin_depth.cache_clear()
