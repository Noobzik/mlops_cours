import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    from fastapi import FastAPI
    import os, signal, subprocess, time

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 13. FastAPI

    FastAPI allows us to construct API using low code and is easy to learn. It is based on Type hinting and python annotations.
    - It is production ready with a self documentation feature.
    - It is based on OpenAPI and Jscon schema standart.

    /// note
    What will you learn?
    - Construct API for cart management
    - Execute the API locally to interact with the trained model.

    We are building an consumer application to use with the model.
    ///


    <img src="https://media.giphy.com/media/3og0IAQG2BtR13joe4/giphy.gif" />
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    As marimo don't suppport `IPython` for obvious cell dependency and code reproducibility, we will need to create a new temporary file for this training, let's name it `main.py`.
    /// warning
    It should not be part of your kedro project.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The GET method
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    One of the strongest point of FastAPI is how easy to write a route API with few lines.

    For instance, we deploy a small route, displaying `Hello World`
    ```
    # main.py
    from fastapi import FastAPI
    import os, signal, subprocess, time

    app = FastAPI()
    @app.get("/")
    def read_root():
        return {"message": "Hello World"}
    ```

    To run the server, we type the following in the terminal
    ```py
    fastapi dev main.py
    ```
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Then we run the following cell to call at the default endpoint at port 8000.
    """)
    return


@app.cell
def _():
    import requests

    return (requests,)


@app.cell
def _(requests):
    requests.get("http://127.0.0.1:8000").content
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    FastAPI will detect that we are querying the root "/", so it will execute the `read_root` that we have defined.

    - Let's create a route for `cart` so we can manage our own cart. At the moment, it should return "empty cart".

    ```py
    @app.get("/cart")
    def cart():
        return "Empty cart!"
    ```

    As you may noticed, any changes made to the `main.py` will auto-reload the server.
    """)
    return


@app.cell
def _(requests):
    requests.get("http://127.0.0.1:8000/cart").content
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Creating the virtual cart

    Let's fully harness the potential of REST APIs. We will now apply the example we went over regarding APIs—namely, managing a shopping cart that allows users to list, add, edit, or delete products.

    To receive or send data in a REST API, the preferred format is JSON, since this unstructured format does not impose any specific schema and allows each request to return its own unique data. Flask has a `jsonify` module that lets you encode a list or dictionary directly into JSON format.

    We are going to create a class representing the schema of our cart.

    ```
    carts: list[dict] = []

    class CartItem(BaseModel):
        id: int | str
        quantity: int
    ```

    By executing the following cell, we will notice we have the error 422. It means that the request has successfully procesesed, however it fails the data validation.
    """)
    return


@app.cell
def _(requests):
    requests.post("http://127.0.0.1:8000/cart", json={
        'id': "je8zng",
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    So we need to change the query to accept both keys, `id` and `quantity`
    """)
    return


@app.cell
def _(requests):
    requests.post("http://127.0.0.1:8000/cart", json={
        "id": "je8zng",
        "quantity": 4
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Now we got our expected result from the server, which is 200. But if we call `cart` endpoint as a `GET` method, we won't see our product.

    Therefore, we need to update the `GET` method
    """)
    return


@app.cell
def _(requests):
    requests.get("http://127.0.0.1:8000/cart").json()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    So it will become as such
    ```py
    @app.get("/cart")
    def cart():
        return carts
    ```
    """)
    return


@app.cell
def _(requests):
    requests.get("http://127.0.0.1:8000/cart").json()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### PATCH Method

    Let's now add the ability to update a product's quantity. To do this, the REST architecture recommends using the PATCH verb to update a resource. The `edit_cart` function will trigger the instructions to modify a product's quantities.

    ```py
    @app.patch("/cart")
    def edit_cart(item: CartItem):
        for existing in carts:
            if existing["id"] == item.id:
                # On remplace la quantité
                existing["quantity"] = item.quantity
                return {}
        # Le produit n'existe pas : on ne peut pas le mettre à jour
        raise HTTPException(status_code=404, detail="Product not found.")
    ```
    """)
    return


@app.cell
def _(requests):
    requests.patch("http://127.0.0.1:8000/cart", json={
        'id': "aaaaa",
        'quantity': 10
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    If we try to edit an item that does not exists, it will throw an error.

    However, when the item indeed exists, it will perform the update by replacing the value.
    """)
    return


@app.cell
def _(requests):
    requests.patch("http://127.0.0.1:8000/cart", json={
        'id': "je8zng",
        'quantity': 10
    })
    return


@app.cell
def _(requests):
    requests.get("http://127.0.0.1:8000/cart").json()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### DELETE Method

    The final feature is the ability to remove an item from the shopping cart; therefore, the “quantity” field is no longer needed. However, we still need to check for valid data, therefore, a class `CartItemID` shall be implemented

    ```py
    class CartItemId(BaseModel):
        id: int | str

    @app.delete("/cart")
    def remove_from_cart(item: CartItemId):
        for i, existing in enumerate(carts):
            if existing["id"] == item.id:
                # On supprime le produit du panier
                del carts[i]
                return {}
        # Le produit n'existait pas : on ne peut pas supprimer
        raise HTTPException(status_code=404, detail="Product not found.")
    ```
    """)
    return


@app.cell
def _(requests):
    requests.delete("http://127.0.0.1:8000/cart", json={
        'id': "je8zng"
    })
    return


@app.cell
def _(requests):
    requests.get("http://127.0.0.1:8000/cart").json()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## ✔️ Conclusion

    Integrating REST architecture is straightforward with FastAPI.

    - We've seen that it's very easy to build a REST API.
    - We were able to interact with the API and add features to it.

    > ➡️ The final step is to integrate the machine learning model into the API so we can calculate predictions from a remote server.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ```py
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    app = FastAPI()
    carts: list[dict] = []

    @app.get("/")
    def read_root():
        return "Hello World"

    @app.get("/cart")
    def cart():
        return carts

    class CartItem(BaseModel):
        id: int | str
        quantity: int


    @app.post("/cart")
    def add_to_cart(cart_item: CartItem):
        # Produit déjà présent : on additionne les quantités
        for existing in carts:
            if existing["id"] == cart_item.id:
                existing["quantity"] += cart_item.quantity
                return {}
        # Sinon, on l'ajoute
        carts.append(cart_item.model_dump())
        return {}

    @app.patch("/cart")
    def edit_cart(item: CartItem):
        for existing in carts:
            if existing["id"] == item.id:
                # On remplace la quantité
                existing["quantity"] = item.quantity
                return {}
        # Le produit n'existe pas : on ne peut pas le mettre à jour
        raise HTTPException(status_code=404, detail="Product not found.")

    class CartItemId(BaseModel):
        id: int | str

    @app.delete("/cart")
    def remove_from_cart(item: CartItemId):
        for i, existing in enumerate(carts):
            if existing["id"] == item.id:
                # On supprime le produit du panier
                del carts[i]
                return {}
        # Le produit n'existait pas : on ne peut pas supprimer
        raise HTTPException(status_code=404, detail="Product not found.")
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
