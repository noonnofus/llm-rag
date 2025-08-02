def generate_reponse(prompt, model, tokenizer):
    inputs = tokenizer(prompt, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=True,
        top_p=0.95,
        temperature=0.7,
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()