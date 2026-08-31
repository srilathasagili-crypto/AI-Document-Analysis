"""
data_analyzer.py
-----------------
Lets the user ask natural-language questions about CSV/Excel data.
Uses a LangChain pandas DataFrame agent (LLM writes & runs pandas code
under the hood) to compute the answer, powered by Google Gemini.
"""

from typing import Dict, Optional

import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.agents.agent_toolkits.pandas.base import (
    create_pandas_dataframe_agent,
)
from langchain.agents.agent_types import AgentType

from src.config import GEMINI_API_KEY, GEMINI_CHAT_MODEL, LLM_TEMPERATURE


class DataAnalyzer:
    """Holds one or more named DataFrames and answers questions about them."""

    def __init__(self):
        self.dataframes: Dict[str, pd.DataFrame] = {}

    def add_dataframe(self, name: str, df: pd.DataFrame):
        self.dataframes[name] = df

    def has_data(self) -> bool:
        return len(self.dataframes) > 0

    def get_dataframe(self, name: Optional[str] = None) -> Optional[pd.DataFrame]:
        if not self.dataframes:
            return None
        if name and name in self.dataframes:
            return self.dataframes[name]
        # Default to the most recently added dataframe.
        return list(self.dataframes.values())[-1]

    def summary(self) -> str:
        """A short human-readable summary of all loaded tabular files."""
        lines = []
        for name, df in self.dataframes.items():
            lines.append(
                f"- **{name}**: {df.shape[0]} rows x {df.shape[1]} columns "
                f"(columns: {', '.join(map(str, df.columns[:8]))}"
                f"{', ...' if len(df.columns) > 8 else ''})"
            )
        return "\n".join(lines)

    def ask(self, question: str, name: Optional[str] = None) -> str:
        """Ask a natural-language question about the (most recent) dataframe."""
        df = self.get_dataframe(name)
        if df is None:
            return "No CSV/Excel data has been uploaded yet."

        llm = ChatGoogleGenerativeAI(
            model=GEMINI_CHAT_MODEL,
            temperature=LLM_TEMPERATURE,
            google_api_key=GEMINI_API_KEY,
        )

        # Gemini does not support the OpenAI-style "functions" agent, so we
        # use the standard ReAct (zero-shot) agent type instead, which works
        # with any chat model via plain text tool-calling.
        agent = create_pandas_dataframe_agent(
            llm,
            df,
            agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=False,
            allow_dangerous_code=True,
            handle_parsing_errors=True,
        )

        try:
            response = agent.invoke({"input": question})
            return response.get("output", "I couldn't compute an answer.")
        except Exception as exc:  # pragma: no cover - defensive
            return f"I ran into an error analyzing the data: {exc}"
