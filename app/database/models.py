from sqlalchemy import Column, Integer, String, Float, Date
from app.database.db import Base

class Product(Base):
    __tablename__ = "products"
    id = Column(Integer, primary_key=True, index=True)
    store_id = Column(String, index=True)
    item_id = Column(String, index=True)
    latest_price = Column(Float)
    latest_inventory = Column(Float)
    latest_date = Column(Date)
