/*
 * HealthVision AI — service worker.
 *
 * Caches the app shell so the installed app opens instantly and still shows its
 * last UI offline. API calls are never cached: they always go to the network so
 * calories, water and journal data stay live.
 */

const CACHE_NAME = 'healthvision-ai-v10';

const PRECACHE_URLS = [
  '/',
  '/manifest.webmanifest',
  '/static/css/style.css?v=10',
  '/static/js/app.js?v=10',
  '/static/images/logo-healthvision.png',
  '/static/icons/icon-192.png',
  '/static/icons/icon-512.png',
  '/static/images/meal_breakfast.png',
  '/static/images/meal_lunch.png',
  '/static/images/meal_dinner.png',
  '/static/images/meal_snacks.png',
  '/static/samples/apple_sample.jpg',
  '/static/samples/banana_sample.jpg',
  '/static/samples/salad_sample.jpg',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    (async () => {
      const cache = await caches.open(CACHE_NAME);
      await Promise.all(
        PRECACHE_URLS.map((url) =>
          cache.add(new Request(url, { cache: 'reload' })).catch(() => {})
        )
      );
      await self.skipWaiting();
    })()
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    (async () => {
      const keys = await caches.keys();
      await Promise.all(keys.filter((key) => key !== CACHE_NAME).map((key) => caches.delete(key)));
      await self.clients.claim();
    })()
  );
});

self.addEventListener('fetch', (event) => {
  const { request } = event;

  if (request.method !== 'GET') return;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname.startsWith('/api/')) return; // always live data

  // Navigations: network first, cached shell as offline fallback.
  if (request.mode === 'navigate') {
    event.respondWith(
      (async () => {
        try {
          const fresh = await fetch(request);
          const cache = await caches.open(CACHE_NAME);
          cache.put('/', fresh.clone()).catch(() => {});
          return fresh;
        } catch (error) {
          const cached = await caches.match('/');
          return cached || Response.error();
        }
      })()
    );
    return;
  }

  // Static assets: network first so a fresh deploy applies on the first load,
  // with the cached copy as the offline fallback.
  event.respondWith(
    (async () => {
      try {
        const fresh = await fetch(request);
        if (fresh && fresh.status === 200 && fresh.type === 'basic') {
          const cache = await caches.open(CACHE_NAME);
          cache.put(request, fresh.clone()).catch(() => {});
        }
        return fresh;
      } catch (error) {
        const cached = await caches.match(request);
        return cached || Response.error();
      }
    })()
  );
});
