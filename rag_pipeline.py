from db.context import DatabaseContext

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chat_models import init_chat_model

import os


class RAGPipeline:
    def __init__(self, connection_string: str):
        self.db_context = DatabaseContext(connection_string)
        self.embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.llm = init_chat_model(
            "openai/gpt-oss-120b",
            model_provider="groq",
            api_key=os.getenv("GROQ_API_KEY"),
        )
        self.vector_store = None
        self.chat_history = []
        self.prompt = ChatPromptTemplate.from_template(
            """
            You are a database assistant.

            Previous conversation:
            {chat_history}

            Relevant database schema:
            {context}

            User question:
            {question}

            Answer the question using the schema context.
            If table or column information is missing, say so.
            """
        )

    def _chunk_database_info(self) -> list[Document]:
        chunks = []

        schema = self.db_context.get_table_info()

        statements = [
            stmt.strip()
            for stmt in schema.split("CREATE TABLE")
            if stmt.strip()
        ]

        for stmt in statements:
            table_sql = "CREATE TABLE " + stmt

            try:
                table_name = table_sql.split('"')[1]
            except Exception:
                table_name = "unknown"

            chunks.append(
                Document(
                    page_content=table_sql,
                    metadata={"table_name": table_name},
                )
            )

        return chunks

    def _build_vector_store(self):
        documents = self._chunk_database_info()

        self.vector_store = FAISS.from_documents(
            documents,
            self.embedding_model,
        )

    def _get_chat_history(self) -> str:
        history = []

        for message in self.chat_history:
            role = "User" if isinstance(message, HumanMessage) else "Assistant"
            history.append(f"{role}: {message.content}")

        return "\n".join(history)

    def retrieve(self, query: str, k: int = 4) -> str:
        docs = self.vector_store.similarity_search(query, k=k)

        return "\n\n".join(
            doc.page_content
            for doc in docs
        )

    def ask(self, question: str) -> str:
        context = self.retrieve(question)

        chain = self.prompt | self.llm

        response = chain.invoke(
            {
                "question": question,
                "context": context,
                "chat_history": self._get_chat_history(),
            }
        )

        # update memory
        self.chat_history.append(HumanMessage(content=question))
        self.chat_history.append(AIMessage(content=response.content))

        return response.content

    def clear_memory(self):
        self.chat_history = []
