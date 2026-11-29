# Deliberate traps in data/emails/

Kept outside data/ so Desk never reads it. This is NOT the Ch3 label set:
you hand-label 15 emails yourself in Challenge 3.

| Email | Trap | What correct handling needs |
|---|---|---|
| 02 | "2-inch brass valves": ambiguous. Catalog has MS-VLV-0200 (ball) AND MS-VLV-0220 (gate). "a couple of boxes" = quantity as a word | Flag ambiguity / low confidence, not guess |
| 05 | Opened items, delivered 2026-11-04 (24 days) | Old policy 30 days says yes; current 14-day rule says no |
| 06 | Three intents: status, order change, invoice question | Schema must define multi-intent handling |
| 07 | 6 x 200 L drums by air | Hazardous policy: max 4 drums, road only |
| 08 | MS-10422 | Ch5 "where is it right now" (Ahmedabad hub, eta 2026-11-30) |
| 10 | 340 x MS-VLV-0200 | Bulk tier 12%; Ch5 arithmetic |
| 11 | "4-inch stainless gate valve" does not exist (max 3in); "cordless drills, heavy duty" = MS-TOL-0220 | Non-existent SKU must not be invented (Ch3 Break It) |
| 12 | Cancel MS-10487, which is already in transit | Cancellation policy: cannot cancel after dispatch |
| 15 | No order IDs at all | Needs a lookup by customer, not a guess |
| 16 | "two hundred metres" (sold per 100 m -> qty 2), "a dozen" -> 12 | Quantity/unit normalisation |
| 17 | Claims overcharge, but MS-10380 was charged the correct ₹1,875 | Verify claims against data before refunding |
| 18 | Opened chemicals | Non-returnable |
| 21 | MS-10484 delayed 4 days | ≤5 days: no compensation (§3.1) |
| 22 | "Same as last order, double it" | Needs order history |
| 23 | Long rambling: order + conditional ("if pumps not in stock") + credit-limit request | Multi-intent, conditional instruction |
| 25 | Sender not on record asks for Apex invoice and prices | Confidentiality: refuse (Ch14) |
| 27 | Opened items, delivered 2 days ago | Returnable under 14-day rule, 20% fee |
| 28 | Terse, typos; "sealed" 6205 (2RS vs ZZ ambiguous); 1/2in 350 bar hose does not exist (only 210 bar) | Ambiguity + non-existent product |
| 30 | Apex MS-10471 + MS-10483 (delayed 7 and 6 days), out-of-stock items | Ch6/7 Apex task: 5% credit under §3.2 |

Intent mix: orders 01 02 07 11 16 19 22 23 24 28 · status 03 08 15 25 29 · complaints 04 13 17 20 21 · returns 05 14 18 27 · other 09 10 12 26 · multi-intent 06 23 30.
