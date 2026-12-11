# Loan Risk Explorer: "Saving vs. approving everyone" for every purpose and term

This is the dashboard's KPI card (conservative model, default cut-off 0.70, 155,256 held-back test loans) for every loan purpose × term filter. Each value is the **saving per application** compared with approving everyone. *Italic* cells have fewer than 100 test loans and are too small to trust.

| Loan purpose | 36 months | 60 months | Both terms | Test loans (36 / 60) |
|---|---:|---:|---:|---:|
| **All purposes** | $8 | **$97** | $16 | 141,686 / 13,570 |
| Small business | **$103** | **$245** | **$123** | 1,750 / 280 |
| House | $81 | *$223* | $100 | 642 / *98* |
| Moving | $58 | *$207* | $65 | 997 / *50* |
| Debt consolidation | $12 | **$124** | $23 | 80,170 / 8,717 |
| Other | −$2 | $98 | $5 | 7,810 / 583 |
| Major purchase | $4 | $37 | $6 | 3,074 / 260 |
| Credit card | $0 | $29 | $2 | 34,390 / 2,333 |
| Car | $3 | $22 | $5 | 1,591 / 189 |
| Medical | −$4 | *$378* | $15 | 1,590 / *83* |
| Wedding | $14 | *$51* | $20 | 366 / *83* |
| Vacation | $22 | *−$46* | $21 | 961 / *25* |
| Renewable energy | *$79* | *−$383* | $32 | *97* / *11* |
| Educational | *$138* | *−$2,297* | *$72* | *72* / *2* |
| Home improvement | **−$6** | **−$42** | **−$9** | 8,176 / 856 |

## Paragraph for the slide / script

> The saving depends far more on the loan term than on the purpose. Across all purposes the model saves $97 per application on 60-month loans and only $8 on 36-month loans, about twelve times as much. Long loans default more often (25% against 14%), so catching them pays off. Small-business loans save the most per application: $103 on 36 months and $245 on 60 months. The biggest pot of money is 60-month debt-consolidation loans: $124 per application across 8,717 loans, about $1.08 million, which is 43% of the model's total test-set saving of $2.51 million with only 6% of the loans. Home improvement is the one large purpose where the model loses money at this cut-off, on both terms, because it turns away more good borrowers than the defaults it catches are worth. A lender would use a looser cut-off there.

## Notes for Q&A

- Saving = what approving everyone in that filter would cost minus what the model's decisions cost, at $4,977 per approved loan that is charged off and $2,297 per rejected good loan (the team's estimates).
- These numbers are the dashboard's own: pick the purpose and term in the Loan Risk Explorer with the cut-off left at 0.70 and the card shows the same value.
- Cells with fewer than 100 loans (in italics) swing wildly: educational 60-month is just 2 loans.

Full numbers: `final-code and output/outputs/saving_by_purpose_term.csv`.
