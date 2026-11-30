"""CUDA inference for the summary round-trip pipeline."""


def cuda_memory():
    import torch
    return (torch.cuda.reset_peak_memory_stats,
            lambda: {"peak_bytes": torch.cuda.max_memory_allocated()},
            lambda: None)


def generator(plan):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo = plan["cuda_models"]["generator"]
    tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        repo, trust_remote_code=True, dtype=torch.bfloat16, device_map={"": 0}
    ).eval()

    def generate(prompt, schema):
        instruction = "Return only JSON matching this schema: " + str(schema.model_json_schema())
        messages = [{"role": "system", "content": "/no_think"},
                    {"role": "user", "content": prompt + "\n" + instruction}]
        inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False,
                                    max_new_tokens=plan["generation_tokens"])
        raw = tokenizer.decode(output[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True)
        return raw.strip().removeprefix("```json").removesuffix("```").strip()

    return generate


def verifier(plan):
    import torch
    from bitsandbytes.nn import Linear4bit
    from transformers import AutoTokenizer, BitsAndBytesConfig, JevForDecision, pipeline

    repo = plan["cuda_models"]["verifier"]
    revision = plan["cuda_models"]["verifier_revision"]
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["proj"],
    )
    model = JevForDecision.from_pretrained(
        repo, revision=revision, dtype=torch.bfloat16,
        device_map={"": 0}, quantization_config=quantization,
    ).eval()
    if not any(isinstance(layer, Linear4bit) for layer in model.model.modules()):
        raise RuntimeError("JEV backbone did not load in 4-bit.")
    if isinstance(model.proj, Linear4bit) or model.proj.weight.dtype != torch.bfloat16:
        raise RuntimeError("JEV decision projection must remain BF16.")
    print(f"JEV loaded with an NF4 backbone and BF16 decision head; "
          f"CUDA memory allocated: {torch.cuda.memory_allocated() / 1024**3:.1f} GiB",
          flush=True)
    if model.decision_config.adapter:
        model.load_adapter(repo, revision=revision,
                           adapter_kwargs={"subfolder": model.decision_config.adapter})
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    judge = pipeline("decision", model=model, tokenizer=tokenizer)
    questions = {"verdict": {"type": "choice", "instructions": plan["prompts"]["jev"],
                             "criteria": {"pass": "", "fail": ""}}}

    def decide(state):
        result = judge({"state": state, "questions": questions})["verdict"]
        if result.get("choice") not in {"pass", "fail"}:
            raise ValueError(f"Unexpected JEV verdict: {result}")
        return result

    return decide
