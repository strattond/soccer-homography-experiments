<template>
  <div class="job-line">
    <span>{{ statusText }}</span>
    <progress :max=" Math.max( 1, total ) " :value=" completed "></progress>
    <button class="danger" :disabled=" !active " @click="$emit( 'cancel' )">{{ cancelling ? "Cancelling..." : "Cancel job"
      }}</button>
  </div>
  <details class="job-logs" @toggle="$emit( 'logs-toggle', ( $event.currentTarget as HTMLDetailsElement ).open )">
    <summary>Application logs</summary>
    <div class="button-row">
      <button class="secondary" @click="$emit( 'refresh-logs' )">Refresh logs</button>
      <button class="secondary" @click="$emit( 'clear-logs' )">Clear view</button>
    </div>
    <pre>{{ logs.join( "\n" ) }}</pre>
  </details>
</template>

<script setup lang="ts">
  defineProps<{
    statusText: string;
    total: number;
    completed: number;
    active: boolean;
    cancelling: boolean;
    logs: string[];
  }>();

  defineEmits<{
    cancel: [];
    "refresh-logs": [];
    "clear-logs": [];
    "logs-toggle": [ open: boolean ];
  }>();
</script>
