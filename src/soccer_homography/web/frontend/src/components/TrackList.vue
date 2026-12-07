<template>
  <section class="panel">
    <div class="section-title"><h2>Tracks</h2><span>{{ tracks.length }} track(s)</span></div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Track</th><th>Frames</th><th>Person at frame</th></tr></thead>
        <tbody>
          <tr v-for="track in tracks" :key="track.id" :class="{ selected: track.id === selectedTrackId }" @click="$emit('select', track.id)">
            <td>{{ track.id }}</td><td>{{ track.box_count }}</td><td>{{ personName(track.person_id) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="form-row">
      <label for="track-select">Selected track</label>
      <select id="track-select" :value="selectedTrackId ?? ''" @change="selectTrack">
        <option value="">None</option>
        <option v-for="track in tracks" :key="track.id" :value="track.id">Track {{ track.id }} ({{ track.box_count }} boxes)</option>
      </select>
      <span></span>
    </div>
    <div class="form-row">
      <label for="person-select">Participant</label>
      <select id="person-select" :value="personId ?? ''" @change="selectPerson">
        <option value="">Unknown</option>
        <option v-for="person in participants" :key="person.person_id" :value="person.person_id">{{ personName(person.person_id) }}</option>
      </select>
      <button :disabled="selectedTrackId === null" @click="$emit('assign-person')">Assign segment</button>
    </div>
    <div class="button-row">
      <button class="secondary" :disabled="selectedTrackId === null" @click="$emit('identify', 'CLIP')">Suggest role (CLIP)</button>
      <button class="secondary" :disabled="selectedTrackId === null" @click="$emit('identify', 'VLM')">Suggest role (VLM)</button>
    </div>
    <div v-if="identification" class="identification-results">
      <p>{{ identification.role ? `Suggested role: ${friendly(identification.role)}` : "No unique role suggestion (vote tie or unknown)." }}</p>
      <p>{{ Object.entries(identification.votes ?? {}).map(([role, count]) => `${friendly(role)}: ${count}`).join(" · ") }}</p>
      <button v-if="identification.role" @click="$emit('apply-role', identification.role)">Apply suggested role to current segment</button>
    </div>
    <div class="crop-gallery">
      <figure v-for="crop in crops" :key="`${crop.track_id}-${crop.segment_start}-${crop.frame}`">
        <img :src="`/api/crops/${crop.track_id}/${crop.segment_start}/${crop.frame}.png`" :alt="`Track ${crop.track_id} frame ${crop.frame}`">
        <figcaption>Frame {{ crop.frame }}: {{ friendly(crop.role || "not analyzed") }}</figcaption>
      </figure>
    </div>
  </section>
</template>

<script setup lang="ts">
import type { CropItem, IdentificationResult, Participant, TrackSnapshot } from "../types";

const props = defineProps<{
  tracks: TrackSnapshot[];
  participants: Participant[];
  selectedTrackId: number | null;
  personId: number | null;
  crops: CropItem[];
  identification: IdentificationResult | null;
}>();

const emit = defineEmits<{
  select: [trackId: number | null];
  "update:personId": [personId: number | null];
  "assign-person": [];
  identify: [model: "CLIP" | "VLM"];
  "apply-role": [role: string];
}>();

function selectTrack(event: Event): void {
  const value = (event.currentTarget as HTMLSelectElement).value;
  emit("select", value ? Number(value) : null);
}

function selectPerson(event: Event): void {
  const value = (event.currentTarget as HTMLSelectElement).value;
  emit("update:personId", value ? Number(value) : null);
}

function personName(personId: number | null): string {
  if (personId === null) return "Unknown";
  const person = props.participants.find((item) => item.person_id === personId);
  if (!person) return `Person #${personId}`;
  const name = `${person.first_name} ${person.last_name}`.trim();
  return person.shirt_number === null ? name : `${name} (#${person.shirt_number})`;
}

function friendly(value: string): string {
  return value.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}
</script>
