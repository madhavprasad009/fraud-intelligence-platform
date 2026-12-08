# Fraud Investigation Rulebook (knowledge base for the AI assistant)

## R1 Account takeover pattern
A fraudster gains control of a customer account, TRANSFERs most or all of the balance to another
customer account, and that account then performs a CASH_OUT. A transfer that empties the sender
account and is followed by a cash-out within a few hours is a strong account-takeover signal.

## R2 Mule (collector) accounts
A mule account receives money from many unrelated senders in a short period and quickly moves it out.
Signals: high number of unique senders, money in roughly equal to money out, low resting balance.
Action: place the receiver account under review and check all of its incoming transfers.

## R3 Balance inconsistency
When sender balance before minus amount does not equal sender balance after, or the receiver balance
does not increase after receiving money, the record is inconsistent. In PaySim this frequently appears
in fraud records. Treat it as a supporting signal, not proof.

## R4 Large amount relative to balance
An amount close to 100 percent of the available balance is unusual for normal customers, who usually
keep some money in the account. Ratio above 0.9 on TRANSFER or CASH_OUT increases risk.

## R5 Velocity
Several transactions from the same sender within 24 hours, especially to new receivers, suggest
automated or hurried activity typical of fraud.

## R6 Unusual time
Normal customer activity peaks during the day. Large transfers between midnight and 6 am deserve
extra attention.

## R7 Decision policy
- Probability >= 0.90: transaction is BLOCKED automatically and the customer is contacted.
- Probability 0.50 to 0.90: transaction is sent to an analyst for REVIEW.
- Below 0.50: APPROVED, but still monitored.
The machine learning model makes the risk score. The AI assistant only explains the score and
summarises evidence; it never overrides the model or the analyst.

## R8 Investigation report checklist
1. Transaction details (id, time, type, amount, accounts).
2. Model risk score and decision.
3. Top contributing factors from SHAP.
4. Network findings for sender and receiver.
5. Recommended action and next steps for the analyst.

## R9 Limitations
The model is trained on PaySim, a synthetic mobile-money dataset. Results describe a prototype
evaluated on public data, not a deployed banking product.
