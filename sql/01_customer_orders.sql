-- 01_customer_orders.sql
-- One row per valid order, with the real customer (customer_unique_id), value, delivery and review.
-- Runs in DuckDB directly on the raw Olist CSVs in data/raw.
create or replace table customer_orders as
with orders as (
    select order_id, customer_id, order_status,
           cast(order_purchase_timestamp as timestamp)      as purchased_at,
           cast(order_delivered_customer_date as timestamp) as delivered_at,
           cast(order_estimated_delivery_date as timestamp) as estimated_at
    from read_csv('data/raw/olist_orders_dataset.csv', header = true, all_varchar = true)
    where order_status not in ('canceled', 'unavailable')
),
customers as (
    select customer_id, customer_unique_id, customer_state as state
    from read_csv('data/raw/olist_customers_dataset.csv', header = true, all_varchar = true)
),
items as (
    select i.order_id,
           count(*)                                            as item_count,
           count(distinct i.seller_id)                         as seller_count,
           sum(cast(i.price as double))                        as items_value,
           sum(cast(i.freight_value as double))                as freight_value,
           arg_max(coalesce(t.product_category_name_english, p.product_category_name, 'unknown'),
                   cast(i.price as double))                    as main_category
    from read_csv('data/raw/olist_order_items_dataset.csv', header = true, all_varchar = true) i
    left join read_csv('data/raw/olist_products_dataset.csv', header = true, all_varchar = true) p using (product_id)
    left join read_csv('data/raw/product_category_name_translation.csv', header = true, all_varchar = true) t
           using (product_category_name)
    group by i.order_id
),
payments as (
    select order_id,
           max(cast(payment_installments as integer))                      as installments,
           arg_max(payment_type, cast(payment_value as double))            as payment_type,
           bool_or(payment_type = 'voucher')                               as used_voucher
    from read_csv('data/raw/olist_order_payments_dataset.csv', header = true, all_varchar = true)
    where payment_type <> 'not_defined'
    group by order_id
),
reviews as (   -- latest review per order
    select order_id,
           arg_max(cast(review_score as integer), cast(review_answer_timestamp as timestamp))       as review_score,
           arg_max(review_comment_message is not null and trim(review_comment_message) <> '',
                   cast(review_answer_timestamp as timestamp))                                     as has_comment,
           max(cast(review_creation_date as timestamp))                                            as reviewed_at
    from read_csv('data/raw/olist_order_reviews_dataset.csv', header = true, all_varchar = true,
                  quote = '"', escape = '"')
    group by order_id
)
select
    o.order_id, c.customer_unique_id, c.state, o.purchased_at, o.delivered_at, o.estimated_at,
    i.item_count, i.seller_count, i.items_value, i.freight_value,
    i.items_value + i.freight_value                                  as order_value,
    i.main_category, p.installments, p.payment_type, coalesce(p.used_voucher, false) as used_voucher,
    r.review_score, coalesce(r.has_comment, false) as has_comment, r.reviewed_at,
    row_number() over (partition by c.customer_unique_id order by o.purchased_at, o.order_id) as order_number
from orders o
join customers c using (customer_id)
join items i using (order_id)          -- drops a handful of orders with no items
left join payments p using (order_id)
left join reviews r using (order_id)
order by c.customer_unique_id, o.purchased_at, o.order_id;
