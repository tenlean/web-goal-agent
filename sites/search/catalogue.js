// The library catalogue and search logic shared by the search pages.
const BOOKS = [
  ["a-year-in-the-garden", "A Year in the Garden", "Mara Quill", 2015, 4.2, "gardening"],
  ["garden-birds", "Garden Birds of Britain", "Owen Tate", 2009, 3.9, "nature"],
  ["kitchen-garden", "Herbs for the Kitchen Garden", "Lena Fry", 2018, 4.4, "gardening cooking"],
  ["shade-garden", "The Shade Garden", "Pia Holm", 2001, 3.7, "gardening"],
  ["small-garden", "Small Garden Design", "Ravi Mehta", 2020, 4.6, "gardening design"],
  ["winter-garden", "The Winter Garden", "Ada Wolfe", 1995, 4.0, "gardening"],
  ["vegetable-garden", "Vegetable Garden Basics", "Tom Ash", 2012, 4.1, "gardening"],
  ["history-of-tea", "A Short History of Tea", "Wen Li", 2011, 4.3, "tea history"],
  ["green-tea", "Green Tea at Home", "Kiko Sato", 2016, 4.0, "tea cooking"],
  ["tea-and-empire", "Tea and Empire", "Joan Pike", 2003, 4.4, "tea history"],
  ["tea-ceremonies", "Tea Ceremonies of the World", "Nora Vance", 2004, 3.8, "tea travel"],
  ["tea-estates", "Tea Estates of Assam", "Dev Bora", 2008, 4.2, "tea travel"],
  ["tea-for-beginners", "Tea for Beginners", "Sam Cole", 2021, 3.5, "tea"],
  ["afternoon-tea", "The Afternoon Tea Book", "Elsie Bright", 1999, 3.6, "tea cooking"],
  ["tea-clipper", "The Tea Clipper Race", "Hugh Barlow", 1987, 4.5, "tea history ships"],
  ["tea-planter", "The Tea Planter's Daughter", "Rosa Lind", 2013, 4.1, "tea fiction"],
  ["ancient-ships", "Ancient Ships", "Ola Berg", 2017, 4.2, "history ships"],
  ["castles", "Castles: A History", "Bea Moss", 2006, 3.9, "history"],
  ["bicycle", "History of the Bicycle", "Lou Grant", 2014, 3.8, "history"],
  ["rome", "Rome: A History", "Carl Dunn", 1998, 4.0, "history travel"],
  ["map-makers", "The Map Makers: A History", "Ines Roth", 2010, 4.9, "history maps"],
  ["bread", "Bread at Home", "Ana Ruiz", 2019, 4.0, "cooking"],
  ["clouds", "Clouds Explained", "Ben Ward", 2007, 3.9, "science"],
  ["deep-sea", "Deep Sea Life", "Ivy Moor", 2015, 4.4, "science nature"],
  ["knots", "Easy Knots", "Pat Lowe", 1992, 3.4, "crafts"],
  ["fermenting", "Fermenting Everything", "Max Hale", 2018, 4.1, "cooking"],
  ["jazz-piano", "Jazz Piano Basics", "Cy Dean", 2005, 3.8, "music"],
  ["kites", "Kites and Kite Flying", "Uma Khan", 1989, 3.7, "crafts"],
  ["night-sky", "Night Sky Atlas", "Leo Park", 2012, 4.7, "science"],
  ["origami", "Origami for All", "Yui Mori", 2000, 3.9, "crafts"],
  ["quiet-lakes", "Quiet Lakes", "Finn Lund", 2016, 4.0, "travel nature"],
  ["urban-sketching", "Urban Sketching", "Zoe Kent", 2022, 4.3, "art"],
  ["walking-coast", "Walking the Coast", "Ned Shaw", 2011, 3.8, "travel"],
  ["yoga", "Yoga at Dawn", "Ria Das", 2019, 3.6, "health"],
].map(([id, title, author, year, rating, subjects]) => ({ id, title, author, year, rating, subjects }));

const PAGE_SIZE = 5;
const SORTS = {
  title: { label: "Title (A-Z)", compare: (a, b) => a.title.localeCompare(b.title, "en") },
  rating: { label: "Rating (highest first)", compare: (a, b) => b.rating - a.rating || a.title.localeCompare(b.title, "en") },
  year: { label: "Year (newest first)", compare: (a, b) => b.year - a.year || a.title.localeCompare(b.title, "en") },
};

function searchBooks(query, sort) {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const matches = BOOKS.filter((book) => {
    const haystack = `${book.title} ${book.author} ${book.subjects}`.toLowerCase();
    return words.every((word) => haystack.includes(word));
  });
  return matches.sort((SORTS[sort] || SORTS.title).compare);
}
