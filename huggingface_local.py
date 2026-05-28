from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task='text-generation',
    pipeline_kwargs=dict(
        temperature=0.9,
        max_new_token=100
    )
)


model = ChatHuggingFace(llm=llm)

result = model.invoke("what is the capital of India")
print(result)