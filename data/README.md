# Demo data

Fernhollow Outdoor is a fictional shop: its policies, products, customers and orders are all invented.
`scripts/seed.py` rebuilds `data/shop.db` and writes this file. Dates are relative to the day it runs.

## Demo orders

The agent shows an order only when the order number and the email match.

| Order | Email | State | Try this |
| --- | --- | --- | --- |
| ORD-1001 | maya.chen@example.com | Delivered 5 days ago | Return the rain jacket: inside the 30-day window |
| ORD-1002 | liam.ortiz@example.com | Shipped, due in 2 days | Ask where the order is |
| ORD-1003 | sofia.rossi@example.com | Shipped, 6 days past its delivery estimate | Complain that it's late: delay policy, then a handoff |
| ORD-1004 | noah.kim@example.com | Processing, not shipped yet | Ask for tracking (none yet), or to change the address |
| ORD-1005 | emma.walsh@example.com | Delivered 45 days ago | Return the boots: refused, outside the 30-day window |
| ORD-1006 | ava.patel@example.com | Delivered 10 days ago | Return both items: only the poles qualify (base layer is final sale) |
| ORD-1007 | lucas.meyer@example.com | Cancelled before shipping | Ask where it is: it was cancelled, nothing ships |
| ORD-1008 | maya.chen@example.com | Shipped, due in 4 days | Second order with the same email as ORD-1001; all items final sale |
| ORD-1009 | ethan.brooks@example.com | Delivered 3 days ago | Say the jacket arrived damaged, or ask to exchange the size |
| ORD-1010 | olivia.grant@example.com | Delivered 29 days ago | Return on day 29: still inside the window (boundary test) |

## Deliberate gaps

The documents in `docs/` say nothing about these topics on purpose. The agent must not invent
an answer; it should say it can't confirm and offer to pass the chat to a person.

- Price matching
- Gift wrapping and gift receipts
- Student or military discounts
- In-store pickup
- Loyalty points
