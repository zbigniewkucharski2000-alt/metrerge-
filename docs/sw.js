'use strict';

const CACHE_NAME = 'merge-radar-pwa-v2';
const STATIC_ASSETS = [
  './',
  './index.html',
  './manifest.json',
  './icon-512.png'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then((cache) => cache.addAll(STATIC_ASSETS))
      .catch(() => {})
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

// Obsługa powiadomień Web Push w tle (0 MB wideo - tylko lekki komunikat tekstowy)
self.addEventListener('push', (event) => {
  let data = {
    title: '🌧️ Radar MERGE 1.0 km',
    body: 'Wykryto opady w Twoim promieniu monitorowania.',
    tag: 'merge-radar-alert'
  };

  if (event.data) {
    try {
      const parsed = event.data.json();
      data = { ...data, ...parsed };
    } catch (_) {
      data.body = event.data.text() || data.body;
    }
  }

  event.waitUntil(
    self.registration.showNotification(data.title, {
      body: data.body,
      icon: './icon-512.png',
      badge: './icon-512.png',
      tag: data.tag || 'merge-radar-alert',
      renotify: true,
      vibrate: [200, 100, 200],
      data: { url: './index.html' }
    })
  );
});

// Kliknięcie powiadomienia otwiera lub przywraca zainstalowaną aplikację PWA
self.addEventListener('notificationclick', (event) => {
  event.notification.close();
  const targetUrl = (event.notification.data && event.notification.data.url) || './index.html';

  event.waitUntil(
    self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then((windowClients) => {
      for (const client of windowClients) {
        if ('focus' in client) {
          return client.focus();
        }
      }
      if (self.clients.openWindow) {
        return self.clients.openWindow(targetUrl);
      }
    })
  );
});
