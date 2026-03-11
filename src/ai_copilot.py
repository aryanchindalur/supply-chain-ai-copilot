from __future__ import annotations

import json
from typing import Any, Callable, Dict

import pandas as pd
from openai import OpenAI

from src.analytics import (
    analytics_catalog,
    average_delay_per_warehouse,
    delayed_order_percentage,
    fastest_product,
    fastest_products,
    get_overall_summary,
    orders_delayed_more_than,
    processing_time_summary,
    product_delay_breakdown,
    slowest_products,
    top_delayed_orders,
    warehouse_delay_breakdown,
    warehouse_with_highest_average_delay,
)
from src.config import get_config
from src.prompts import SYSTEM_PROMPT, build_user_prompt


ToolFunction = Callable[..., Any]


def get_openai_client() -> OpenAI:
    """
    Create and return the OpenAI client.
    """
    config = get_config()

    if not config.openai_api_key:
        raise ValueError(
            "OPENAI_API_KEY is missing. Add it to your .env file before using the AI copilot."
        )

    return OpenAI(api_key=config.openai_api_key)


def get_tool_registry() -> Dict[str, ToolFunction]:
    """
    Registry of analytics functions that the AI is allowed to call.
    """
    return {
        "get_overall_summary": get_overall_summary,
        "average_delay_per_warehouse": average_delay_per_warehouse,
        "warehouse_with_highest_average_delay": warehouse_with_highest_average_delay,
        "fastest_products": fastest_products,
        "fastest_product": fastest_product,
        "slowest_products": slowest_products,
        "orders_delayed_more_than": orders_delayed_more_than,
        "top_delayed_orders": top_delayed_orders,
        "warehouse_delay_breakdown": warehouse_delay_breakdown,
        "product_delay_breakdown": product_delay_breakdown,
        "processing_time_summary": processing_time_summary,
        "delayed_order_percentage": delayed_order_percentage,
    }


def get_tool_schemas() -> list[dict]:
    """
    JSON schemas describing the available analytics tools for OpenAI function calling.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": "get_overall_summary",
                "description": "Get overall summary statistics for the dataset.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "average_delay_per_warehouse",
                "description": "Get average shipping delay for each warehouse.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "warehouse_with_highest_average_delay",
                "description": "Find the warehouse with the highest average shipping delay.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "fastest_products",
                "description": "Find the fastest products by average shipping delay.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "top_n": {
                            "type": "integer",
                            "description": "Number of products to return.",
                            "minimum": 1,
                            "maximum": 50,
                        }
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "fastest_product",
                "description": "Find the single fastest shipping product.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "slowest_products",
                "description": "Find the slowest products by average shipping delay.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "top_n": {
                            "type": "integer",
                            "description": "Number of products to return.",
                            "minimum": 1,
                            "maximum": 50,
                        }
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "orders_delayed_more_than",
                "description": "Return all orders delayed more than a threshold number of days.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "days": {
                            "type": "integer",
                            "description": "Delay threshold in days.",
                            "minimum": 0,
                            "maximum": 365,
                        }
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "top_delayed_orders",
                "description": "Return the top N most delayed orders.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "top_n": {
                            "type": "integer",
                            "description": "Number of delayed orders to return.",
                            "minimum": 1,
                            "maximum": 100,
                        }
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "warehouse_delay_breakdown",
                "description": "Return delay details for a specific warehouse.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "warehouse_name": {
                            "type": "string",
                            "description": "Exact warehouse name to analyze.",
                        }
                    },
                    "required": ["warehouse_name"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "product_delay_breakdown",
                "description": "Return delay details for a specific product.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "product_name": {
                            "type": "string",
                            "description": "Exact product name to analyze.",
                        }
                    },
                    "required": ["product_name"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "processing_time_summary",
                "description": "Return processing time summary statistics.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "delayed_order_percentage",
                "description": "Return the percentage of orders delayed more than a given threshold.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "days": {
                            "type": "integer",
                            "description": "Delay threshold in days.",
                            "minimum": 0,
                            "maximum": 365,
                        }
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            },
        },
    ]


def _normalize_tool_args(tool_name: str, tool_args: dict[str, Any]) -> dict[str, Any]:
    """
    Fill default values and sanitize tool arguments before function execution.
    """
    defaults_by_tool = {
        "fastest_products": {"top_n": 5},
        "slowest_products": {"top_n": 5},
        "orders_delayed_more_than": {"days": 3},
        "top_delayed_orders": {"top_n": 10},
        "delayed_order_percentage": {"days": 0},
    }

    normalized_args = dict(tool_args or {})

    if tool_name in defaults_by_tool:
        for key, default_value in defaults_by_tool[tool_name].items():
            normalized_args.setdefault(key, default_value)

    return normalized_args


def _execute_tool(df: pd.DataFrame, tool_name: str, tool_args: dict[str, Any]) -> Any:
    """
    Execute the selected analytics tool against the dataframe.
    """
    registry = get_tool_registry()

    if tool_name not in registry:
        raise ValueError(f"Unsupported tool requested by AI: {tool_name}")

    normalized_args = _normalize_tool_args(tool_name, tool_args)
    tool_function = registry[tool_name]

    return tool_function(df, **normalized_args) if normalized_args else tool_function(df)


def _result_to_preview(result: Any) -> dict[str, Any]:
    """
    Convert tool output into a compact preview for UI rendering.
    """
    if isinstance(result, pd.DataFrame):
        return {
            "type": "dataframe",
            "row_count": int(len(result)),
            "columns": list(result.columns),
            "preview": result.head(10).to_dict(orient="records"),
        }

    if isinstance(result, dict):
        return {
            "type": "dict",
            "content": result,
        }

    return {
        "type": "text",
        "content": str(result),
    }


def _generate_business_explanation(
    client: OpenAI,
    user_question: str,
    tool_name: str,
    tool_args: dict[str, Any],
    result_preview: dict[str, Any],
) -> str:
    """
    Ask the model to generate a concise business explanation grounded in tool output.
    """
    explanation_prompt = f"""
User question:
{user_question}

Tool used:
{tool_name}

Tool arguments:
{json.dumps(tool_args, ensure_ascii=False)}

Tool result preview:
{json.dumps(result_preview, ensure_ascii=False, default=str)}

Write a concise business-friendly explanation of the result.
Rules:
- Do not invent values not present in the tool result preview.
- Keep it short and clear.
- If the result is empty, explain that no matching records were found.
- Mention the tool result directly and accurately.
"""

    response = client.chat.completions.create(
        model="gpt-5-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(user_question)},
        ],
    )

    return response.choices[0].message.content.strip()


def answer_supply_chain_question(df: pd.DataFrame, user_question: str) -> dict[str, Any]:
    """
    Main AI copilot entry point.

    Returns a structured response:
    - selected tool
    - tool arguments
    - raw result
    - explanation
    - metadata
    """
    client = get_openai_client()

    tool_schemas = get_tool_schemas()

    response = client.chat.completions.create(
        model="gpt-5-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(user_question)},
        ],
        tools=tool_schemas,
        tool_choice="auto",
    )

    message = response.choices[0].message

    if not message.tool_calls:
        return {
            "success": False,
            "question": user_question,
            "tool_name": None,
            "tool_args": {},
            "result": None,
            "result_preview": None,
            "explanation": (
                "I could not confidently map that question to a supported analytics function yet. "
                "Try asking about warehouse delays, product speed, delayed orders, or summary metrics."
            ),
            "supported_tools": analytics_catalog(),
        }

    tool_call = message.tool_calls[0]
    tool_name = tool_call.function.name
    raw_args = tool_call.function.arguments or "{}"

    try:
        tool_args = json.loads(raw_args)
    except json.JSONDecodeError:
        tool_args = {}

    result = _execute_tool(df, tool_name, tool_args)
    result_preview = _result_to_preview(result)

    explanation = _generate_business_explanation(
        client=client,
        user_question=user_question,
        tool_name=tool_name,
        tool_args=tool_args,
        result_preview=result_preview,
    )

    return {
        "success": True,
        "question": user_question,
        "tool_name": tool_name,
        "tool_args": _normalize_tool_args(tool_name, tool_args),
        "result": result,
        "result_preview": result_preview,
        "explanation": explanation,
        "supported_tools": analytics_catalog(),
    }