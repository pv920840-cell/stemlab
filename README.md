# Stem Lab

Model-based stem separation for Android, built to be usable with a screen reader.

Choose a model, download it, pick a song, separate, and the stems are saved to the phone. Everything
runs on the phone. No accounts, no ads, no analytics.

## What works today

- **MDX-Net KARA 2** splits a lead vocal from the backing. It is a karaoke model, so it is at its
  best on a track that is already mostly vocal.
- **MedleyVox Duet Split** separates one vocal track into two singers, saved as Singer A and
  Singer B, with a swap button for when they come out the other way round.

Other families in the catalogue are listed so the shape of the app is visible, and say plainly that
their engine is not in the build yet.

## Building

You need a JDK 17 and an Android SDK with API 36 installed.

```
./gradlew assembleRelease
```

Release builds are signed with a keystore that is not in this repository, so a build from source is
unsigned unless you supply your own.

## Licence

GPL-3.0. See LICENSE.

Releases, including the APKs, are at https://github.com/pv920840-cell/stemlab/releases
