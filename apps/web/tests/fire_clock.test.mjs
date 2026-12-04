import test from "node:test";
import assert from "node:assert/strict";
import { FireClock } from "../src/buildings/fire_clock.ts";

test("one simulation second needs a full elapsed second", () => {
  let now = 400;
  const clock = new FireClock(() => now);
  clock.play(0);
  now = 1399;
  assert.equal(clock.target(0, 600, 10), 0);
  assert.equal(clock.delay(0), 1);
  now = 1400;
  assert.equal(clock.target(0, 600, 10), 1);
});

test("slow sequential requests catch up within the advance limit without resetting time", () => {
  let now = 0;
  const clock = new FireClock(() => now);
  clock.play(20);
  now = 1000;
  assert.equal(clock.target(20, 600, 10), 21);
  now = 3500; // The first response arrives late; it confirmed second 21.
  assert.equal(clock.target(21, 600, 10), 23);
  now = 4000;
  assert.equal(clock.target(23, 600, 10), 24);
  now = 30000;
  assert.equal(clock.target(24, 600, 10), 34);
  assert.equal(clock.target(34, 600, 10), 44);
  assert.equal(clock.target(44, 600, 10), 50);
  assert.equal(clock.target(50, 600, 10), 50);
});

test("pause time is excluded and manual advancement has a new play origin", () => {
  let now = 0;
  const clock = new FireClock(() => now);
  clock.play(0);
  now = 2200;
  clock.pause();
  now = 62200;
  assert.equal(clock.target(2, 600, 10), 2);
  clock.play(12); // A manual ten-second step was confirmed while paused.
  now += 999;
  assert.equal(clock.target(12, 600, 10), 12);
  now += 1;
  assert.equal(clock.target(12, 600, 10), 13);
});

test("the clock never advances beyond the exercise end or before play", () => {
  let now = 0;
  const clock = new FireClock(() => now);
  assert.equal(clock.target(0, 600, 10), 0);
  clock.play(599);
  now = 10000;
  assert.equal(clock.target(599, 600, 10), 600);
});
