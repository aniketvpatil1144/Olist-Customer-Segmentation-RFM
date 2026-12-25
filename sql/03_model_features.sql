-- 03_model_features.sql
-- One row per customer whose FIRST order was between 2017-01-01 and 2018-01-31.
-- Score date = first purchase + 30 days. Only facts known by the score date are used:
-- delivery and review details are set to "not yet known" if they happened later.
-- Target: the customer places another order 31 to 210 days after the first one.
-- The cohort ends on 2018-01-31 so every customer has the full 210-day window before the data ends (Sep 2018).
create or replace table model_data as
with firsts as (
    select * from customer_orders where order_number = 1
),
later as (
    select customer_unique_id,
           min(purchased_at) filter (where order_number >= 2)                                     as next_order_at,
           count(*) filter (where order_number >= 2)                                              as later_orders
    from customer_orders group by 1
),
second_in_window as (
    select f.customer_unique_id,
           bool_or(o.order_number >= 2
                   and o.purchased_at >  f.purchased_at + interval 30 day
                   and o.purchased_at <= f.purchased_at + interval 210 day)                       as repeat_31_210,
           sum(case when o.order_number >= 2
                     and o.purchased_at >  f.purchased_at + interval 30 day
                     and o.purchased_at <= f.purchased_at + interval 210 day
                    then o.order_value else 0 end)                                                as repeat_value_31_210,
           bool_or(o.order_number >= 2 and o.purchased_at <= f.purchased_at + interval 30 day)    as reordered_within_30d
    from firsts f join customer_orders o using (customer_unique_id)
    group by 1
)
select
    f.customer_unique_id,
    f.purchased_at                                                        as first_order_at,
    cast(date_trunc('month', f.purchased_at) as date)                     as cohort_month,
    f.state,
    f.order_value, f.items_value, f.freight_value,
    f.freight_value / nullif(f.order_value, 0)                            as freight_share,
    f.item_count, f.seller_count, f.main_category,
    f.installments, f.payment_type, f.used_voucher,
    isodow(f.purchased_at) in (6, 7)                                      as weekend_purchase,
    hour(f.purchased_at)                                                  as purchase_hour,
    -- delivery, only if it happened by the score date
    case when f.delivered_at <= f.purchased_at + interval 30 day then true else false end          as delivered_by_score_date,
    case when f.delivered_at <= f.purchased_at + interval 30 day
         then date_diff('day', f.purchased_at, f.delivered_at) end                                 as days_to_deliver,
    case when f.delivered_at <= f.purchased_at + interval 30 day
         then cast(f.delivered_at as date) > cast(f.estimated_at as date)
         when f.estimated_at < f.purchased_at + interval 30 day then true   -- promised date passed, still not delivered
         else false end                                                                             as late_by_score_date,
    -- review, only if written by the score date
    case when f.reviewed_at <= f.purchased_at + interval 30 day then f.review_score end            as review_score,
    case when f.reviewed_at <= f.purchased_at + interval 30 day then f.has_comment else false end  as review_has_comment,
    coalesce(s.reordered_within_30d, false)                                                         as reordered_within_30d,
    coalesce(s.repeat_31_210, false)                                                                as target_repeat,
    coalesce(s.repeat_value_31_210, 0)                                                              as repeat_value
from firsts f
left join second_in_window s using (customer_unique_id)
where f.purchased_at >= timestamp '2017-01-01' and f.purchased_at < timestamp '2018-02-01'
order by f.customer_unique_id;
