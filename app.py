import json
import os
import sys
import boto3
import streamlit as st

# Embeddings & LLMs
from langchain_community.embeddings import BedrockEmbeddings
from langchain_aws import BedrockLLM


####
from langchain_aws.chat_models import BedrockChat
########

# Text Splitter
from langchain.text_splitter import RecursiveCharacterTextSplitter

# PDF Loader
from langchain_community.document_loaders import PyPDFDirectoryLoader

# Vector DB
from langchain.vectorstores import FAISS

# Prompts & Chains
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA


# ------------------ BEDROCK CLIENT --------------------

bedrock = boto3.client(service_name="bedrock-runtime",
    region_name="us-east-1")

bedrock_embeddings = BedrockEmbeddings(
    model_id="amazon.titan-embed-text-v1",
    client=bedrock
)

# ------------------ DATA INGESTION --------------------

def data_ingestion():
    loader = PyPDFDirectoryLoader("data")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=10000,
        chunk_overlap=1000
    )

    docs = text_splitter.split_documents(documents)
    return docs


# ------------------ VECTOR STORE --------------------

def get_vector_store(docs):
    vectorstore_faiss = FAISS.from_documents(
        docs,
        bedrock_embeddings
    )
    vectorstore_faiss.save_local("faiss_index")


# ------------------ LLM MODELS --------------------

# def get_claude_llm():
#     return BedrockLLM(
#         client=bedrock,
#         model_id="anthropic.claude-3-sonnet-20240229-v1:0",
#         model_kwargs={"max_tokens": 512}
#     )

def get_claude_llm():
    return BedrockChat(
        client=bedrock,
        model_id="anthropic.claude-3-sonnet-20240229-v1:0",
        model_kwargs={"max_tokens": 512}
    )


# def get_llama2_llm():
#     return BedrockLLM(
#         client=bedrock,
#         model_id="meta.llama2-70b-chat-v1",
#         model_kwargs={'max_gen_len': 512}
#     )

def get_llama3_llm():
    return BedrockChat(
        client=bedrock,
        model_id="meta.llama3-70b-instruct-v1:0",
        model_kwargs={"max_gen_len": 512}
    )


# ------------------ PROMPT TEMPLATE --------------------

prompt_template = """

Human: Use the following context to answer the question.
Provide at least 250 words with clear and detailed explanations.
If you don’t know the answer, just say so.

<context>
{context}
</context>

Question: {question}

Assistant:
"""

PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)


# ------------------ RESPONSE FUNCTION --------------------

def get_response_llm(llm, vectorstore_faiss, query):
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore_faiss.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        ),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )

    result = qa({"query": query})
    return result["result"]


# ------------------ STREAMLIT UI --------------------

def main():
    st.set_page_config("Chat PDF")
    st.header("Chat with PDF using AWS Bedrock 💁")

    user_question = st.text_input("Ask a question from the PDF files")

    with st.sidebar:
        st.title("Update or Create Vector Store")
        
        if st.button("Vectors Update"):
            with st.spinner("Processing..."):
                docs = data_ingestion()
                get_vector_store(docs)
                st.success("Vector Store Created")

    if st.button("Claude Output"):
        with st.spinner("Processing..."):
            faiss_index = FAISS.load_local(
                "faiss_index",
                bedrock_embeddings,
                allow_dangerous_deserialization=True
            )
            llm = get_claude_llm()
            st.write(get_response_llm(llm, faiss_index, user_question))
            st.success("Done")

    if st.button("Llama3 Output"):
        with st.spinner("Processing..."):
            faiss_index = FAISS.load_local(
                "faiss_index",
                bedrock_embeddings,
                allow_dangerous_deserialization=True
            )
            llm = get_llama3_llm()
            st.write(get_response_llm(llm, faiss_index, user_question))
            st.success("Done")


if __name__ == "__main__":
    main()
