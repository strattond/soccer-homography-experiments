<template>
  <div class="clip-picker">
    <label for="clip-select">Registered clip</label>
    <select id="clip-select" :value=" modelValue ?? '' " :disabled=" loading " @change=" selectClip ">
      <option value="">Select a clip</option>
      <option v-for=" clip in clips " :key=" clip.id " :value=" clip.id ">
        {{ clip.id }} · {{ clip.date }} · {{ clip.match }} · {{ clip.camera }} · #{{ clip.sequence }}
      </option>
    </select>
    <button type="button" :disabled=" loading " @click="$emit( 'load' )">
      {{ loading ? "Loading..." : "Load clip" }}
    </button>
    <span v-if=" error " class="clip-picker-error" role="alert">{{ error }}</span>
  </div>
</template>

<script setup lang="ts">
  import type { ClipSummary } from "../types";

  defineProps<{
    clips: ClipSummary[];
    modelValue: number | null;
    loading: boolean;
    error: string;
  }>();

  const emit = defineEmits<{
    "update:modelValue": [ clipId: number | null ];
    load: [];
  }>();

  function selectClip( event: Event ): void {
    const value = ( event.currentTarget as HTMLSelectElement ).value;
    emit( "update:modelValue", value ? Number( value ) : null );
  }
</script>
