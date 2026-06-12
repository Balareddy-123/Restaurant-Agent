import os


from dotenv import load_dotenv
from typing import TypedDict
import re

from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

print("API KEY FOUND:", api_key is not None)

if api_key:
    print("API KEY:", api_key[:10])

# Gemini Model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3
)

MENU_ITEMS = [
    {
        "name": "Veg Burger",
        "price": 120,
        "vegetarian": True,
        "vegan": False,
        "contains_dairy": True
    },
    {
        "name": "Margherita Pizza",
        "price": 250,
        "vegetarian": True,
        "vegan": False,
        "contains_dairy": True
    },
    {
        "name": "French Fries",
        "price": 80,
        "vegetarian": True,
        "vegan": True,
        "contains_dairy": False
    },
    {
        "name": "Coke",
        "price": 40,
        "vegetarian": True,
        "vegan": True,
        "contains_dairy": False
    },
    {
        "name": "Grilled Chicken",
        "price": 280,
        "vegetarian": False,
        "vegan": False,
        "contains_dairy": False
    }
]

# Stores customer order
current_order = []


class State(TypedDict):
    customer_input: str
    response: str


def restaurant_agent(state: State):

    user_message = state["customer_input"].lower()

    filtered_menu = MENU_ITEMS.copy()

    # Add ordered items to cart
    for item in MENU_ITEMS:
        if item["name"].lower() in user_message:
            current_order.append(item)

    # Budget constraint
    budget_match = re.search(r"(\d+)", user_message)

    if "budget" in user_message and budget_match:
        budget = int(budget_match.group(1))

        filtered_menu = [
            item for item in filtered_menu
            if item["price"] <= budget
        ]

    # Vegetarian constraint
    if "vegetarian" in user_message:
        filtered_menu = [
            item for item in filtered_menu
            if item["vegetarian"]
        ]

    # Vegan constraint
    if "vegan" in user_message:
        filtered_menu = [
            item for item in filtered_menu
            if item["vegan"]
        ]

    # Lactose intolerant constraint
    if "lactose" in user_message:
        filtered_menu = [
            item for item in filtered_menu
            if not item["contains_dairy"]
        ]

    # Calculate bill
    if "total" in user_message or "bill" in user_message:

        if not current_order:
            return {
                "response": "You haven't ordered anything yet."
            }

        total = sum(item["price"] for item in current_order)

        items = "\n".join(
            [
                f"- {item['name']} ₹{item['price']}"
                for item in current_order
            ]
        )

        return {
            "response": f"""
Your Order:

{items}

Total Bill: ₹{total}
"""
        }

    menu_text = "\n".join(
        [
            f"{item['name']} - ₹{item['price']}"
            for item in filtered_menu
        ]
    )

    prompt = f"""
You are a smart restaurant ordering assistant.

Customer request:
{user_message}

Available menu after applying constraints:

{menu_text}

Current Order:
{[item['name'] for item in current_order]}

Rules:
- Recommend only items shown above.
- If customer orders an item, acknowledge it.
- Explain why recommendations match requirements.
- If no items match, politely inform the customer.
- Be friendly and concise.
"""

    result = llm.invoke(prompt)

    return {
        "response": result.content
    }


# LangGraph Setup
graph_builder = StateGraph(State)

graph_builder.add_node("agent", restaurant_agent)

graph_builder.add_edge(START, "agent")
graph_builder.add_edge("agent", END)

graph = graph_builder.compile()

print("=== Restaurant AI Agent ===")
print("Type 'exit' to quit.")

while True:

    user_input = input("\nCustomer: ")

    if user_input.lower() == "exit":
        print("Goodbye!")
        break

    result = graph.invoke(
        {
            "customer_input": user_input
        }
    )

    print("\nAI:", result["response"])