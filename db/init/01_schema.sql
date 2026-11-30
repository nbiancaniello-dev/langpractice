-- Runs once, the first time the Postgres volume is created.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE productos (
    id            SERIAL PRIMARY KEY,
    sku           TEXT UNIQUE NOT NULL,
    nombre        TEXT NOT NULL,
    categoria     TEXT NOT NULL,
    precio        NUMERIC(12, 2) NOT NULL,      -- ARS
    stock         INTEGER NOT NULL DEFAULT 0,
    stock_minimo  INTEGER NOT NULL DEFAULT 5
);

CREATE TABLE clientes (
    id      SERIAL PRIMARY KEY,
    nombre  TEXT NOT NULL,
    email   TEXT UNIQUE NOT NULL
);

CREATE TABLE pedidos (
    id               SERIAL PRIMARY KEY,
    numero           TEXT UNIQUE NOT NULL,        -- e.g. P-1001
    cliente_id       INTEGER NOT NULL REFERENCES clientes(id),
    fecha            TIMESTAMPTZ NOT NULL,
    estado           TEXT NOT NULL CHECK (estado IN ('pendiente', 'preparando', 'enviado', 'entregado', 'cancelado')),
    metodo_entrega   TEXT NOT NULL CHECK (metodo_entrega IN ('retiro', 'envio')),
    codigo_seguimiento TEXT
);

CREATE TABLE pedido_items (
    pedido_id        INTEGER NOT NULL REFERENCES pedidos(id),
    producto_id      INTEGER NOT NULL REFERENCES productos(id),
    cantidad         INTEGER NOT NULL CHECK (cantidad > 0),
    precio_unitario  NUMERIC(12, 2) NOT NULL,
    PRIMARY KEY (pedido_id, producto_id)
);

-- Read-only view the owner tools will query for sales figures.
CREATE VIEW ventas AS
SELECT p.fecha::date            AS dia,
       pr.sku,
       pr.nombre                AS producto,
       pr.categoria,
       i.cantidad,
       i.cantidad * i.precio_unitario AS total
FROM pedidos p
JOIN pedido_items i ON i.pedido_id = p.id
JOIN productos pr   ON pr.id = i.producto_id
WHERE p.estado <> 'cancelado';
