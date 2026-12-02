import math

def inventory_recommendation(avg_daily_demand: float, inventory_on_hand: float,
                              lead_time_days: int, coverage_days: int = 14,
                              safety_factor: float = 0.5) -> dict:
    """Recommend replenishment using configurable safety stock and coverage."""
    demand = max(0.0, float(avg_daily_demand))
    stock = max(0.0, float(inventory_on_hand))
    lead = max(1, int(lead_time_days))
    coverage = max(1, int(coverage_days))
    safety = demand * math.sqrt(lead) * max(0.0, float(safety_factor))
    reorder_point = demand * lead + safety
    target_stock = demand * (lead + coverage) + safety
    order_qty = max(0, math.ceil(target_stock - stock))
    status = "REORDER" if stock <= reorder_point else ("OVERSTOCK" if stock > target_stock * 1.5 else "HEALTHY")
    return {
        "average_daily_demand": round(demand, 2),
        "inventory_on_hand": round(stock, 2),
        "lead_time_days": lead,
        "safety_stock": round(safety, 2),
        "reorder_point": round(reorder_point, 2),
        "target_stock": round(target_stock, 2),
        "recommended_order_quantity": order_qty,
        "status": status
    }
