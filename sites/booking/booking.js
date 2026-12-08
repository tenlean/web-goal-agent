// Rooms and bookings shared by the room-booking pages. Bookings live in
// localStorage; a fresh browser starts with one existing booking.
const ROOMS = [
  { name: "Garden Room", seats: 6 },
  { name: "Library", seats: 10 },
  { name: "Boardroom", seats: 16 },
];
const DATES = ["2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"];

function readBookings() {
  const saved = localStorage.getItem("bookings");
  if (saved === null) {
    return [
      { reference: "BK-1000", room: "Library", date: "2026-12-16", attendees: 8,
        purpose: "Quarterly review", status: "Confirmed" },
    ];
  }
  return JSON.parse(saved);
}

function writeBookings(bookings) {
  localStorage.setItem("bookings", JSON.stringify(bookings));
}

function describeBooking(b) {
  return `${b.room} - ${b.date} - ${b.attendees} attendees - ${b.purpose} - ${b.status} (${b.reference})`;
}
