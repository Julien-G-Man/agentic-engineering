import instructor
from openai import OpenAI
from pydantic import BaseModel
from .inference import BaseClient
from .schemas import InferenceResponse
    

def generate_structured(req, schema: type[BaseModel], prompt: str):
    if req.provider in ("openai", "anthropic"):
        client = instructor.from_openai(OpenAI())
        return client.chat.completions.create(
            model=req.model,
            response_model=schema,
            messages=[{"role": "user", "content": prompt}],
        )
    try:
        import outlines
    except ImportError as e:
        raise RuntimeError("outlines not installed") from e
    model = outlines.models.ollama(req.model or "llama3.2")
    gen = outlines.generate.json(model, schema)
    return gen(prompt)


async def repair_parse(raw: InferenceResponse, schema: BaseModel, client: type[BaseClient], base_req, prompt, retries=3):
    from .schemas import InferenceRequest

    for _ in range(retries):
        try:
            return schema.model_validate_json(raw)
        except Exception as e:
            req = InferenceRequest(
                provider=base_req.provider,
                model=base_req.model,
                messages=[{"role": "user", "content": f"{prompt}\nBad JSON {e}\n{raw}"}],
                temperature=base_req.temperature,
                top_p=base_req.top_p,
                max_tokens=base_req.max_tokens,
            )
            resp = await client.generate(req)
            raw = resp.text
    raise ValueError("parse failed")
