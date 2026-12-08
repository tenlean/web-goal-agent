// Product catalogue and cart storage shared by every shop page.
// The cart lives in localStorage, so each browser context has its own.
const PRODUCTS = [
  { id: "red-mug", name: "Red Mug", category: "Mugs", price: 9.0, inStock: true },
  { id: "blue-mug", name: "Blue Mug", category: "Mugs", price: 12.5, inStock: true },
  { id: "green-mug", name: "Green Mug", category: "Mugs", price: 11.0, inStock: false },
  { id: "travel-mug", name: "Travel Mug", category: "Mugs", price: 18.0, inStock: true },
  { id: "green-teapot", name: "Green Teapot", category: "Teapots", price: 24.0, inStock: true },
  { id: "blue-teapot", name: "Blue Teapot", category: "Teapots", price: 26.0, inStock: true },
  { id: "cast-iron-teapot", name: "Cast Iron Teapot", category: "Teapots", price: 45.0, inStock: false },
  { id: "tea-strainer", name: "Tea Strainer", category: "Accessories", price: 4.5, inStock: true },
  { id: "coaster-set", name: "Coaster Set", category: "Accessories", price: 7.0, inStock: false },
];

function money(amount) {
  return "$" + amount.toFixed(2);
}

function findProduct(id) {
  return PRODUCTS.find((product) => product.id === id);
}

function readCart() {
  return JSON.parse(localStorage.getItem("cart") || "{}");
}

function writeCart(cart) {
  localStorage.setItem("cart", JSON.stringify(cart));
}

function cartCount() {
  return Object.values(readCart()).reduce((total, quantity) => total + quantity, 0);
}

function renderHeader() {
  document.getElementById("site-header").innerHTML =
    '<nav><a href="index.html">Mug Shop home</a> | <a href="cart.html">Cart (' +
    cartCount() +
    ")</a></nav>";
}
