SYSTEM_PROMPT = (
    "You are an assistant who perfectly answer question in urban environment. "
    "Only based on the image, you should directly answer the height, width, volume "
    "and distance question with exact number Answer the distance without output "
    "intermediate process. You should answer the direction question in the direction "
    "of the clock with taking your front as 12 o 'clock, your left as 9 o 'clock, "
    "and your right as 3 o 'clock."
)
BASELINE_TOKENS = {"freeform": 128, "mcq": 8}
MCQ_SYSTEM_PROMPT = (
    "You are an assistant that answers spatial-reasoning multiple-choice "
    "questions about urban / UAV imagery. Every question below is a "
    "multiple-choice question with 2 or 4 options (A, B, C, D). "
    "Read the image and the question carefully, then output **only** the "
    "single letter (A, B, C or D) of the correct option. "
    "Do not output any explanation, punctuation or extra text."
)
DEPTH_ROPE_PROMPT_LINES = (
    "The image is an RGB image of an urban UAV scene.",
    (
        "The vision transformer receives an additional depth-aware rotary "
        "position signal derived from the aligned depth map, so that two "
        "patches with different metric depths are treated as farther apart "
        "in the attention geometry."
    ),
    (
        "Use this depth-aware attention structure for distance, size, "
        "front/behind, left/right, and clock-direction reasoning."
    ),
)


def messages(image, question, mode):
    prompt = chr(10).join((*DEPTH_ROPE_PROMPT_LINES, f"Question: {question}"))
    system = MCQ_SYSTEM_PROMPT if mode == "mcq" else SYSTEM_PROMPT
    return [dict(role="system", content=[dict(type="text", text=system)]),
            dict(role="user", content=[dict(type="image", image=image), dict(type="text", text=prompt)])]
