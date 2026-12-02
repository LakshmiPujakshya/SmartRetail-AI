from app.services.inventory import inventory_recommendation

def test_inventory_recommendation_reorders_when_below_reorder_point():
    result = inventory_recommendation(10, 5, 3)
    assert result["status"] == "REORDER"
    assert result["recommended_order_quantity"] > 0

def test_inventory_recommendation_is_nonnegative():
    result = inventory_recommendation(0, 0, 2)
    assert result["recommended_order_quantity"] == 0
    assert result["safety_stock"] == 0
