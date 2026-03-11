from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class AppConfig:
    """
    Central configuration object for the application.
    Keeping config in one place makes the code easier to maintain and test.
    """
    app_name: str = "Supply Chain AI Copilot"
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    max_upload_size_mb: int = 200


def get_config() -> AppConfig:
    """
    Return a config object. This function gives us a single place
    to evolve config later if needed.
    """
    return AppConfig()


# -------------------------------------------------------------------
# Canonical column names used internally across the project.
# No matter what the CSV says (Order Date / order_date / orderDate),
# we map it to one standard internal name.
# -------------------------------------------------------------------

COLUMN_ALIASES: Dict[str, List[str]] = {
    "order_id": [
        "order_id",
        "order id",
        "orderid",
        "id",
        "shipment_id",
        "shipment id",
    ],
    "order_date": [
        "order_date",
        "order date",
        "orderdate",
        "purchase_date",
        "purchase date",
        "created_at",
        "created date",
    ],
    "ship_date": [
        "ship_date",
        "ship date",
        "shipdate",
        "shipping_date",
        "shipping date",
        "dispatched_date",
        "dispatch_date",
        "dispatch date",
    ],
    "delivery_date": [
        "delivery_date",
        "delivery date",
        "deliverydate",
        "delivered_date",
        "delivered date",
    ],
    "warehouse": [
        "warehouse",
        "warehouse_name",
        "warehouse name",
        "fulfillment_center",
        "fulfillment center",
        "location",
    ],
    "product": [
        "product",
        "product_name",
        "product name",
        "sku_name",
        "sku name",
        "item",
        "item_name",
        "item name",
    ],
    "quantity": [
        "quantity",
        "qty",
        "units",
        "order_quantity",
        "order quantity",
    ],
    "carrier": [
        "carrier",
        "shipping_carrier",
        "shipping carrier",
        "courier",
        "logistics_partner",
    ],
    "destination": [
        "destination",
        "city",
        "destination_city",
        "destination city",
        "region",
        "state",
        "customer_location",
    ],
    "status": [
        "status",
        "shipment_status",
        "shipment status",
        "order_status",
        "order status",
    ],
}


# Minimum required internal columns for the assignment MVP
REQUIRED_COLUMNS = [
    "order_date",
    "ship_date",
    "warehouse",
    "product",
]

# Nice-to-have columns that improve usefulness if present
OPTIONAL_COLUMNS = [
    "order_id",
    "delivery_date",
    "quantity",
    "carrier",
    "destination",
    "status",
]