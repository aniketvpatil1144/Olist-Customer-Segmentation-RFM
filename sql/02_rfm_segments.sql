-- 02_rfm_segments.sql
-- RFM scores and segments at the snapshot date (the day after the last order in the data).
-- Recency and Monetary are quintiles (5 = best). Frequency is 1, 2 or 3+ orders, because about 97% of
-- Olist customers buy only once, so quintiles of frequency would be meaningless.
create or replace table rfm as
with snapshot as (select cast(max(purchased_at) as date) + 1 as snapshot_date from customer_orders),
per_customer as (
    select customer_unique_id,
           arg_max(state, purchased_at)                                        as state,
           min(purchased_at)                                                   as first_order_at,
           max(purchased_at)                                                   as last_order_at,
           count(*)                                                            as orders,
           sum(order_value)                                                    as monetary,
           date_diff('day', cast(max(purchased_at) as date), (select snapshot_date from snapshot)) as recency_days
    from customer_orders
    group by customer_unique_id
),
scored as (
    select *,
           6 - ntile(5) over (order by recency_days, customer_unique_id)      as r_score,
           case when orders >= 3 then 3 when orders = 2 then 2 else 1 end     as f_score,
           ntile(5) over (order by monetary, customer_unique_id)              as m_score
    from per_customer
)
select *,
       case
           when f_score >= 2 and r_score >= 4 and m_score >= 4  then 'Champions'
           when f_score >= 2 and r_score >= 3                   then 'Loyal'
           when f_score >= 2                                    then 'Lapsed repeat buyers'
           when r_score >= 4 and m_score >= 4                   then 'New high spenders'
           when r_score >= 4                                    then 'New customers'
           when r_score = 3                                     then 'Cooling down'
           when m_score >= 4                                    then 'Big spenders at risk'
           else 'Lost'
       end as segment
from scored
order by customer_unique_id;
