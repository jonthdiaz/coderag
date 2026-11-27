const TAX_RATE = 0.2;

function cartTotal(items) {
  return items.reduce((sum, i) => sum + i.price * i.qty, 0);
}

class Cart {
  constructor() {
    this.items = [];
  }

  addItem(item) {
    this.items.push(item);
  }
}

module.exports = { cartTotal, Cart, TAX_RATE };
