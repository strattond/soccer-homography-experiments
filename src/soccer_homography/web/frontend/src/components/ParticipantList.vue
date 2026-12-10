<template>
  <details class="panel" open>
    <summary>
      <h2>Participants</h2>
    </summary>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Person</th>
            <th>Role</th>
            <th>Update role</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for=" person in participants " :key=" person.person_id ">
            <td>{{ displayName( person ) }}</td>
            <td>{{ friendly( person.role ) }}</td>
            <td>
              <select :value=" person.role " :aria-label=" `Role for ${ displayName( person ) }` "
                @change="changeRole( person.person_id, $event )">
                <option v-for=" role in roles " :key=" role " :value=" role ">{{ friendly( role ) }}</option>
              </select>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <button class="secondary" @click="$emit( 'add-generic' )">Add generic participants</button>
  </details>
</template>

<script setup lang="ts">
  import type { Participant, ParticipationRole } from "../types";

  defineProps<{ participants: Participant[] }>();

  const emit = defineEmits<{
    "update-role": [ personId: number, role: ParticipationRole ];
    "add-generic": [];
  }>();

  const roles: ParticipationRole[] = [ "home_player", "home_goalkeeper", "away_player", "away_goalkeeper", "referee", "unknown" ];

  function changeRole( personId: number, event: Event ): void {
    emit( "update-role", personId, ( event.currentTarget as HTMLSelectElement ).value as ParticipationRole );
  }

  function displayName( person: Participant ): string {
    const name = `${ person.first_name } ${ person.last_name }`.trim();
    return person.shirt_number === null ? name : `${ name } (#${ person.shirt_number })`;
  }

  function friendly( value: string ): string {
    return value.replaceAll( "_", " " ).replace( /\b\w/g, ( letter ) => letter.toUpperCase() );
  }
</script>
